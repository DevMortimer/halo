"""Multi-rank EP=4/EP=8 parity & analytical crossover tests for ep_weight_ship.py."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from halo.distributed.ep_weight_ship import (
    analytical_ep_dispatch_decision,
    ep_moe_forward_adaptive,
    ep_weight_ship_enabled,
    local_expert_weight_bytes,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _local_moe_ffn(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    *,
    swiglu: bool = False,
) -> torch.Tensor:
    out = torch.zeros_like(x)
    n_experts = weights[0].shape[0]
    for e in range(n_experts):
        tok_idx, k_pos = torch.where(topk_idx == e)
        if tok_idx.numel() == 0:
            continue
        xe = x.index_select(0, tok_idx)
        if swiglu:
            w_gate, w_up, w_down = weights
            h = F.silu(xe @ w_gate[e]) * (xe @ w_up[e])
            ye = h @ w_down[e]
        else:
            w_up, w_down = weights
            h = F.relu(xe @ w_up[e]).square()
            ye = h @ w_down[e]
        out = out.index_add(0, tok_idx, ye * topk_w[tok_idx, k_pos].unsqueeze(-1))
    return out


def _reference_token_a2a_moe(
    x_local: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    local_weights: tuple[torch.Tensor, ...],
    group: dist.ProcessGroup,
    *,
    swiglu: bool = False,
) -> torch.Tensor:
    """Exact distributed token all-to-all reference preserving ep_size weight ownership."""
    ep_size = dist.get_world_size(group)
    ep_rank = dist.get_rank(group)
    e_local = local_weights[0].shape[0]

    # Gather per-rank token counts (supports non-uniform token counts across EP ranks).
    local_n = torch.tensor([x_local.shape[0]], dtype=torch.int64)
    all_n = [torch.zeros(1, dtype=torch.int64) for _ in range(ep_size)]
    dist.all_gather(all_n, local_n, group=group)
    counts = [int(t.item()) for t in all_n]
    max_n = max(counts)
    pad_n = max_n - x_local.shape[0]

    class _AllGatherTokens(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t: torch.Tensor):
            bufs = [torch.empty_like(t) for _ in range(ep_size)]
            dist.all_gather(bufs, t.contiguous(), group=group)
            return torch.stack(bufs, dim=0)

        @staticmethod
        def backward(ctx, grad_stacked: torch.Tensor):
            g = grad_stacked.clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM, group=group)
            return g[ep_rank]

    def _pad_and_gather(t: torch.Tensor, *, diff: bool) -> list[torch.Tensor]:
        padded = F.pad(t, (0, 0) * (t.dim() - 1) + (0, pad_n)) if pad_n > 0 else t
        if diff:
            stacked = _AllGatherTokens.apply(padded)
            return [stacked[r, : counts[r]] for r in range(ep_size)]
        bufs = [torch.empty_like(padded) for _ in range(ep_size)]
        dist.all_gather(bufs, padded.contiguous(), group=group)
        return [b[:n] for b, n in zip(bufs, counts, strict=True)]

    xs = _pad_and_gather(x_local, diff=True)
    idxs = _pad_and_gather(topk_idx, diff=False)
    ws = _pad_and_gather(topk_w, diff=True)

    # Every rank computes ONLY its owned experts [ep_rank*e_local, (ep_rank+1)*e_local) over all ranks' tokens.
    e_start = ep_rank * e_local
    e_end = e_start + e_local
    partials = []
    for r in range(ep_size):
        xr, idxr, wr = xs[r], idxs[r], ws[r]
        pr = torch.zeros_like(xr)
        for le in range(e_local):
            ge = e_start + le
            tok_idx, k_pos = torch.where(idxr == ge)
            if tok_idx.numel() == 0:
                continue
            xe = xr.index_select(0, tok_idx)
            if swiglu:
                w_gate, w_up, w_down = local_weights
                ye = (F.silu(xe @ w_gate[le]) * (xe @ w_up[le])) @ w_down[le]
            else:
                w_up, w_down = local_weights
                ye = F.relu(xe @ w_up[le]).square() @ w_down[le]
            pr = pr.index_add(0, tok_idx, ye * wr[tok_idx, k_pos].unsqueeze(-1))
        partials.append(pr)

    # Sum partial outputs from all EP ranks for each rank's tokens (exact token combine).
    class _AllReduceSum(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            out = t.clone()
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            g = grad_out.clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM, group=group)
            return g

    # Pad partials to max_n, reduce across EP, and take this rank's slice.
    padded_partials = [
        F.pad(p, (0, 0, 0, max_n - p.shape[0])) if p.shape[0] < max_n else p for p in partials
    ]
    stacked = torch.stack(padded_partials, dim=0)  # [EP, max_n, H]
    combined = _AllReduceSum.apply(stacked)
    return combined[ep_rank, : counts[ep_rank]]


def _worker_parity(rank: int, world_size: int, port: int, swiglu: bool, dtype_str: str, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        dtype = torch.float64 if dtype_str == "float64" else torch.float32
        e_local = 2
        e_total = world_size * e_local
        hidden = 16
        inter = 12
        top_k = 4
        # Deliberately give ranks non-uniform token counts to test deadlock-free rank-uniform sync.
        n_tokens = 12 + (rank % 3) * 4

        gen_w = torch.Generator().manual_seed(1000 + rank)
        if swiglu:
            w_init = tuple(
                torch.randn(e_local, hidden, inter, generator=gen_w, dtype=dtype) * 0.1
                if i < 2
                else torch.randn(e_local, inter, hidden, generator=gen_w, dtype=dtype) * 0.1
                for i in range(3)
            )
        else:
            w_init = (
                torch.randn(e_local, hidden, inter, generator=gen_w, dtype=dtype) * 0.1,
                torch.randn(e_local, inter, hidden, generator=gen_w, dtype=dtype) * 0.1,
            )

        gen_x = torch.Generator().manual_seed(2000 + rank)
        x_base = torch.randn(n_tokens, hidden, generator=gen_x, dtype=dtype)
        router_logits = torch.randn(n_tokens, e_total, generator=gen_x, dtype=dtype)
        topk_vals, topk_idx = torch.topk(router_logits, k=top_k, dim=-1)
        topk_w_base = F.softmax(topk_vals, dim=-1)
        grad_out = torch.randn(n_tokens, hidden, generator=gen_x, dtype=dtype)

        # Path A: Reference Token All-to-All EP
        x_a = x_base.clone().requires_grad_(True)
        tw_a = topk_w_base.clone().requires_grad_(True)
        w_a = tuple(w.clone().requires_grad_(True) for w in w_init)
        y_a, dec_a = ep_moe_forward_adaptive(
            x_a, topk_idx, tw_a, w_a, dist.group.WORLD,
            compute_local_fn=lambda x, i, tw, fw: _local_moe_ffn(x, i, tw, fw, swiglu=swiglu),
            token_a2a_fn=lambda x, i, tw, lw: _reference_token_a2a_moe(x, i, tw, lw, dist.group.WORLD, swiglu=swiglu),
            force_mode="token_a2a",
        )
        (y_a * grad_out).sum().backward()

        # Path B: Legalized EP Expert-Weight Shipping
        x_b = x_base.clone().requires_grad_(True)
        tw_b = topk_w_base.clone().requires_grad_(True)
        w_b = tuple(w.clone().requires_grad_(True) for w in w_init)
        y_b, dec_b = ep_moe_forward_adaptive(
            x_b, topk_idx, tw_b, w_b, dist.group.WORLD,
            compute_local_fn=lambda x, i, tw, fw: _local_moe_ffn(x, i, tw, fw, swiglu=swiglu),
            token_a2a_fn=lambda x, i, tw, lw: _reference_token_a2a_moe(x, i, tw, lw, dist.group.WORLD, swiglu=swiglu),
            force_mode="weight_ship",
        )
        (y_b * grad_out).sum().backward()

        # Ownership invariant: each rank still holds only [e_local, ...] expert weights!
        assert all(w.shape[0] == e_local for w in w_b)
        assert dec_a.mode == "token_a2a" and dec_b.mode == "weight_ship"

        max_y = float((y_a - y_b).abs().max().item())
        max_dx = float((x_a.grad - x_b.grad).abs().max().item())
        max_dtw = float((tw_a.grad - tw_b.grad).abs().max().item())
        max_dw = max(float((ga.grad - gb.grad).abs().max().item()) for ga, gb in zip(w_a, w_b, strict=True))

        # Path C: Auto crossover mode with high token threshold triggers weight_ship uniformly across all ranks.
        os.environ["HALO_EP_WEIGHT_SHIP"] = "1"
        x_c = x_base.clone().requires_grad_(True)
        tw_c = topk_w_base.clone().requires_grad_(True)
        w_c = tuple(w.clone().requires_grad_(True) for w in w_init)
        y_c, dec_c = ep_moe_forward_adaptive(
            x_c, topk_idx, tw_c, w_c, dist.group.WORLD,
            compute_local_fn=lambda x, i, tw, fw: _local_moe_ffn(x, i, tw, fw, swiglu=swiglu),
            token_a2a_fn=lambda x, i, tw, lw: _reference_token_a2a_moe(x, i, tw, lw, dist.group.WORLD, swiglu=swiglu),
            margin=0.01,
        )
        assert dec_c.mode == "weight_ship"
        assert float((y_c - y_a).abs().max().item()) <= 1e-5

        stats = torch.tensor([max_y, max_dx, max_dtw, max_dw], dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=dist.group.WORLD)
        if rank == 0:
            Path(out_path).write_text(
                json.dumps(
                    {
                        "world_size": world_size,
                        "swiglu": swiglu,
                        "dtype": dtype_str,
                        "max_fwd_diff": float(stats[0].item()),
                        "max_dx_diff": float(stats[1].item()),
                        "max_drouter_diff": float(stats[2].item()),
                        "max_dw_diff": float(stats[3].item()),
                        "auto_mode_triggered": dec_c.mode,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    finally:
        dist.barrier()
        dist.destroy_process_group()


def test_analytical_crossover_real_ep8_models() -> None:
    # Nemotron-3.5-Lightning EP=8: E=128 (E_local=16), top_k=6, latent L=1024, inter=1856, gateless 2 mats BF16.
    nem_local_bytes = 16 * (2 * 1024 * 1856) * 2
    short_dec = analytical_ep_dispatch_decision(4096, 6, 1024, nem_local_bytes, ep_size=8, act_elem_bytes=2)
    long_dec = analytical_ep_dispatch_decision(65536, 6, 1024, nem_local_bytes, ep_size=8, act_elem_bytes=2)
    assert not short_dec.use_weight_shipping and short_dec.mode == "token_a2a"
    assert long_dec.use_weight_shipping and long_dec.mode == "weight_ship"
    assert long_dec.crossover_ratio > 1.5

    # Gemma-4-26B-A4B EP=8: E=128 (E_local=16), top_k=8, H=2816, I=704, SwiGLU 3 mats BF16.
    gemma_local_bytes = 16 * (3 * 2816 * 704) * 2
    g_short = analytical_ep_dispatch_decision(4096, 8, 2816, gemma_local_bytes, ep_size=8, act_elem_bytes=2)
    g_long = analytical_ep_dispatch_decision(32768, 8, 2816, gemma_local_bytes, ep_size=8, act_elem_bytes=2)
    assert g_short.mode == "token_a2a" and g_long.mode == "weight_ship"

    # Default-safe env gate.
    os.environ.pop("HALO_EP_WEIGHT_SHIP", None)
    assert ep_weight_ship_enabled() is False


@pytest.mark.parametrize("world_size,swiglu,dtype_str", [(4, False, "float64"), (8, False, "float32"), (8, True, "float32")])
def test_multirank_ep_weight_ship_parity(tmp_path: Path, world_size: int, swiglu: bool, dtype_str: str) -> None:
    out_file = tmp_path / f"parity_ep{world_size}_{int(swiglu)}_{dtype_str}.json"
    port = _free_port()
    mp.spawn(_worker_parity, args=(world_size, port, swiglu, dtype_str, str(out_file)), nprocs=world_size, join=True)
    res = json.loads(out_file.read_text(encoding="utf-8"))
    tol = 1e-12 if dtype_str == "float64" else 1e-5
    assert res["max_fwd_diff"] < tol, res
    assert res["max_dx_diff"] < tol, res
    assert res["max_drouter_diff"] < tol, res
    assert res["max_dw_diff"] < tol, res
    assert res["auto_mode_triggered"] == "weight_ship"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
