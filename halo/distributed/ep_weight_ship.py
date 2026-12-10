"""Adaptive EP=8 expert-weight shipping vs token all-to-all dispatcher.

Preserves strict ep_size parameter ownership: each rank owns only its local
[E_local, ...] expert weights and optimizer states. At long sequences where
token all-to-all traffic exceeds expert-weight all-gather traffic, gathers
expert weights across the EP group, computes local tokens with zero token
all-to-all or load-imbalance skew, and reduce-scatters weight gradients back
to each rank's owned shard.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist

from halo.env import ep_weight_ship_enabled as _env_ep_weight_ship_enabled


@dataclass(frozen=True)
class EPDispatchDecision:
    use_weight_shipping: bool
    mode: str
    token_a2a_bytes: int
    weight_ship_bytes: int
    crossover_ratio: float
    ep_size: int
    n_tokens: int


def ep_weight_ship_enabled(default: bool = False) -> bool:
    """Default-safe opt-in controlled via halo.env."""
    return True if default else _env_ep_weight_ship_enabled()


def local_expert_weight_bytes(local_weights: tuple[torch.Tensor, ...]) -> int:
    """Total bytes of expert weights owned by one EP rank."""
    return sum(int(w.numel()) * int(w.element_size()) for w in local_weights)


def analytical_ep_dispatch_decision(
    n_tokens: int,
    top_k: int,
    hidden_dim: int,
    local_weight_bytes: int,
    ep_size: int,
    *,
    act_elem_bytes: int = 2,
    margin: float = 1.0,
) -> EPDispatchDecision:
    """Compare per-rank forward ring bytes: token A2A vs weight AG.

    Token all-to-all (dispatch + combine):
        2 * N_tokens * top_k * H * act_elem_bytes * (EP - 1) / EP
    Weight all-gather of E_local owned weights from all EP ranks:
        E_local_weight_bytes * (EP - 1) = E_total_weight_bytes * (EP - 1) / EP
    """
    if ep_size <= 1 or local_weight_bytes <= 0 or n_tokens <= 0:
        w_bytes = max(0, local_weight_bytes * max(ep_size - 1, 0))
        return EPDispatchDecision(False, "token_a2a", 0, w_bytes, 0.0, ep_size, n_tokens)
    token_bytes = (2 * n_tokens * top_k * hidden_dim * act_elem_bytes * (ep_size - 1)) // ep_size
    weight_bytes = local_weight_bytes * (ep_size - 1)
    ratio = float(token_bytes) / float(max(weight_bytes, 1))
    use_ship = float(token_bytes) >= float(weight_bytes) * float(margin)
    return EPDispatchDecision(use_ship, "weight_ship" if use_ship else "token_a2a", token_bytes, weight_bytes, ratio, ep_size, n_tokens)


def select_rank_uniform_dispatch(
    n_tokens: int,
    top_k: int,
    hidden_dim: int,
    local_weight_bytes: int,
    group: dist.ProcessGroup | None,
    *,
    act_elem_bytes: int = 2,
    margin: float = 1.0,
    device: torch.device | None = None,
    force_mode: str | None = None,
) -> EPDispatchDecision:
    """Deadlock-free rank-uniform dispatch decision across an EP group."""
    ep_size = dist.get_world_size(group) if (group is not None and dist.is_initialized()) else 1
    synced_tokens = int(n_tokens)
    if ep_size > 1 and group is not None:
        red_dev = device if (device is not None and dist.get_backend(group) == "nccl") else torch.device("cpu")
        tok_t = torch.tensor([synced_tokens], dtype=torch.int64, device=red_dev)
        dist.all_reduce(tok_t, op=dist.ReduceOp.SUM, group=group)
        synced_tokens = int(tok_t.item()) // ep_size
    dec = analytical_ep_dispatch_decision(
        synced_tokens, top_k, hidden_dim, local_weight_bytes, ep_size, act_elem_bytes=act_elem_bytes, margin=margin
    )
    if force_mode in ("weight_ship", "token_a2a"):
        use_ship = force_mode == "weight_ship" and ep_size > 1
        return EPDispatchDecision(
            use_ship, "weight_ship" if use_ship else "token_a2a",
            dec.token_a2a_bytes, dec.weight_ship_bytes, dec.crossover_ratio, dec.ep_size, dec.n_tokens,
        )
    return dec


class _AllGatherWeightsReduceScatterGrad(torch.autograd.Function):
    """Gather sharded [E_local, ...] weights along dim 0; reduce-scatter summed grads."""

    @staticmethod
    def forward(ctx, local_weight: torch.Tensor, group: dist.ProcessGroup):
        ctx.group = group
        ep_size = dist.get_world_size(group)
        ctx.ep_rank = dist.get_rank(group)
        ctx.local_experts = local_weight.shape[0]
        local_c = local_weight.contiguous()
        full_weight = torch.empty((local_c.shape[0] * ep_size, *local_c.shape[1:]), dtype=local_c.dtype, device=local_c.device)
        if dist.get_backend(group) == "nccl":
            dist.all_gather_into_tensor(full_weight, local_c, group=group)
        else:
            chunks = [torch.empty_like(local_c) for _ in range(ep_size)]
            dist.all_gather(chunks, local_c, group=group)
            torch.cat(chunks, dim=0, out=full_weight)
        return full_weight

    @staticmethod
    def backward(ctx, grad_full: torch.Tensor):
        group = ctx.group
        grad_c = grad_full.contiguous()
        if dist.get_backend(group) == "nccl":
            grad_local = torch.empty((ctx.local_experts, *grad_c.shape[1:]), dtype=grad_c.dtype, device=grad_c.device)
            dist.reduce_scatter_tensor(grad_local, grad_c, op=dist.ReduceOp.SUM, group=group)
            return grad_local, None
        reduced = grad_c.clone()
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=group)
        start = ctx.ep_rank * ctx.local_experts
        return reduced[start : start + ctx.local_experts].contiguous(), None


def all_gather_expert_weights(
    local_weights: tuple[torch.Tensor, ...], group: dist.ProcessGroup | None
) -> tuple[torch.Tensor, ...]:
    """Gather rank-owned [E_local, ...] expert weights across EP with exact grad reduce-scatter."""
    if group is None or not dist.is_initialized() or dist.get_world_size(group) <= 1:
        return local_weights
    return tuple(_AllGatherWeightsReduceScatterGrad.apply(w, group) for w in local_weights)


def ep_moe_forward_adaptive(
    x_local: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    local_weights: tuple[torch.Tensor, ...],
    group: dist.ProcessGroup | None,
    *,
    compute_local_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]], torch.Tensor],
    token_a2a_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]], torch.Tensor],
    margin: float = 1.0,
    force_mode: str | None = None,
) -> tuple[torch.Tensor, EPDispatchDecision]:
    """Dispatch MoE compute via weight-shipping or token all-to-all by analytical byte crossover."""
    if force_mode is None and not ep_weight_ship_enabled(default=False):
        force_mode = "token_a2a"
    decision = select_rank_uniform_dispatch(
        n_tokens=int(x_local.shape[0]),
        top_k=int(topk_idx.shape[1]),
        hidden_dim=int(x_local.shape[-1]),
        local_weight_bytes=local_expert_weight_bytes(local_weights),
        group=group,
        act_elem_bytes=int(x_local.element_size()),
        margin=margin,
        device=x_local.device,
        force_mode=force_mode,
    )
    if decision.use_weight_shipping:
        return compute_local_fn(x_local, topk_idx, topk_weights, all_gather_expert_weights(local_weights, group)), decision
    return token_a2a_fn(x_local, topk_idx, topk_weights, local_weights), decision
