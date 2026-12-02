"""Zero-duplication shared-prefix tree packing, online-LSE Hydragen/DeFT attention, and chunked head log-probs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from halo.env import shared_prefix_min_len, shared_prefix_tree_enabled
from halo.kernels.head_logprobs import (
    SEQ_TILE,
    VOCAB_TILE,
    LowRankDelta,
    _autocast_off,
    _head_logits,
    _logprobs_backward,
    _low_rank_deltas,
    _low_rank_factors,
    _rows,
    _tile_bias,
    _tile_raw,
    _validate_low_rank,
)

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

SHARED_PREFIX_PLAN_KEY = "shared_prefix_plan"
SHARED_PREFIX_ENABLED_ENV = "HALO_SHARED_PREFIX_TREE"
SHARED_PREFIX_MIN_LEN_ENV = "HALO_SHARED_PREFIX_MIN_LEN"
DEFAULT_MIN_SHARED_PREFIX = 64

_FLASH_MAX_HEAD_DIM = 256


def shared_prefix_enabled() -> bool:
    """Return whether automatic shared-prefix tree packing is enabled."""
    return shared_prefix_tree_enabled()


def min_shared_prefix_length(override: int | None = None) -> int:
    """Return the minimum shared prefix length in tokens needed to activate tree packing."""
    if override is not None:
        return max(1, int(override))
    return shared_prefix_min_len(DEFAULT_MIN_SHARED_PREFIX)


if triton is not None:

    @triton.jit
    def _online_lse_merge_inplace_kernel(
        o_self_ptr,
        o_cross_ptr,
        lse_self_ptr,
        lse_cross_ptr,
        stride_os_t,
        stride_os_h,
        stride_oc_t,
        stride_oc_h,
        stride_ls_h,
        stride_ls_t,
        stride_lc_h,
        stride_lc_t,
        head_dim,
        BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0)
        h = tl.program_id(1)

        ls_off = h * stride_ls_h + t * stride_ls_t
        lc_off = h * stride_lc_h + t * stride_lc_t
        ls = tl.load(lse_self_ptr + ls_off).to(tl.float32)
        lc = tl.load(lse_cross_ptr + lc_off).to(tl.float32)

        m = tl.maximum(ls, lc)
        lse_merged = tl.where(
            m == float("-inf"),
            float("-inf"),
            m + tl.log(tl.exp(ls - m) + tl.exp(lc - m)),
        )
        w_self = tl.sigmoid(ls - lc)
        w_cross = 1.0 - w_self

        tl.store(lse_self_ptr + ls_off, lse_merged)
        tl.store(lse_cross_ptr + lc_off, lse_merged)

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim
        os_off = t * stride_os_t + h * stride_os_h + offs_d
        oc_off = t * stride_oc_t + h * stride_oc_h + offs_d
        os = tl.load(o_self_ptr + os_off, mask=mask_d, other=0.0).to(tl.float32)
        oc = tl.load(o_cross_ptr + oc_off, mask=mask_d, other=0.0).to(tl.float32)
        om = w_self * os + w_cross * oc
        tl.store(o_self_ptr + os_off, om.to(o_self_ptr.dtype.element_ty), mask=mask_d)


def _online_lse_merge_inplace(
    o_self_suf: torch.Tensor,
    o_cross: torch.Tensor,
    lse_self_suf: torch.Tensor,
    lse_cross: torch.Tensor,
) -> None:
    """Merge suffix self-attention and prefix cross-attention in place via Milakov-Gimelshein online LSE."""
    n_suf, n_heads, head_dim = o_self_suf.shape
    if n_suf == 0:
        return
    if triton is not None and o_self_suf.is_cuda and o_self_suf.stride(-1) == 1 and o_cross.stride(-1) == 1:
        block_d = triton.next_power_of_2(head_dim)
        _online_lse_merge_inplace_kernel[(n_suf, n_heads)](
            o_self_suf,
            o_cross,
            lse_self_suf,
            lse_cross,
            o_self_suf.stride(0),
            o_self_suf.stride(1),
            o_cross.stride(0),
            o_cross.stride(1),
            lse_self_suf.stride(0),
            lse_self_suf.stride(1),
            lse_cross.stride(0),
            lse_cross.stride(1),
            head_dim,
            BLOCK_D=block_d,
        )
        return
    lse_merged = torch.logaddexp(lse_self_suf, lse_cross)
    w_self = torch.sigmoid(lse_self_suf - lse_cross).transpose(0, 1).unsqueeze(-1)
    o_merged = torch.lerp(o_cross.float(), o_self_suf.float(), w_self).to(o_self_suf.dtype)
    o_self_suf.copy_(o_merged)
    lse_self_suf.copy_(lse_merged)
    lse_cross.copy_(lse_merged)


class _GatherTokensFP32(torch.autograd.Function):
    """Gather tokens along a dimension while summing shared gradients in fp32."""

    @staticmethod
    def forward(ctx, states: torch.Tensor, index: torch.Tensor, dim: int):
        ctx.save_for_backward(index)
        ctx.dim = dim
        ctx.shape = states.shape
        ctx.dtype = states.dtype
        return states.index_select(dim, index)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (index,) = ctx.saved_tensors
        summed = torch.zeros(ctx.shape, dtype=torch.float32, device=grad.device)
        summed.index_add_(ctx.dim, index, grad.float())
        return summed.to(ctx.dtype), None, None


@dataclass
class SharedPrefixAttentionPlan:
    """Zero-gather contiguous-slice varlen plan for 1-level shared-prefix groups plus optional singletons."""

    n_shared_root: int
    n_root: int
    n_total: int
    cu_seqlens_self: torch.Tensor
    max_seqlen_self: int
    cu_seqlens_q_cross: torch.Tensor
    cu_seqlens_k_cross: torch.Tensor
    max_seqlen_q_cross: int
    max_seqlen_k_cross: int
    max_path_len: int
    eff_self_seq: torch.Tensor
    eff_self_pos: torch.Tensor
    eff_cross_seq: torch.Tensor
    eff_cross_pos: torch.Tensor
    group_prefix_lens: tuple[int, ...]
    singleton_lens: tuple[int, ...]
    group_suffix_lens: tuple[tuple[int, ...], ...]
    _sliding_cache: dict[int, dict[str, torch.Tensor | int]] | None = None

    def to(self, device: torch.device, *, non_blocking: bool = True) -> SharedPrefixAttentionPlan:
        """Move plan index tensors to the target device."""
        if self.cu_seqlens_self.device == device:
            return self
        return SharedPrefixAttentionPlan(
            n_shared_root=self.n_shared_root,
            n_root=self.n_root,
            n_total=self.n_total,
            cu_seqlens_self=self.cu_seqlens_self.to(device, non_blocking=non_blocking),
            max_seqlen_self=self.max_seqlen_self,
            cu_seqlens_q_cross=self.cu_seqlens_q_cross.to(device, non_blocking=non_blocking),
            cu_seqlens_k_cross=self.cu_seqlens_k_cross.to(device, non_blocking=non_blocking),
            max_seqlen_q_cross=self.max_seqlen_q_cross,
            max_seqlen_k_cross=self.max_seqlen_k_cross,
            max_path_len=self.max_path_len,
            eff_self_seq=self.eff_self_seq.to(device, non_blocking=non_blocking),
            eff_self_pos=self.eff_self_pos.to(device, non_blocking=non_blocking),
            eff_cross_seq=self.eff_cross_seq.to(device, non_blocking=non_blocking),
            eff_cross_pos=self.eff_cross_pos.to(device, non_blocking=non_blocking),
            group_prefix_lens=self.group_prefix_lens,
            singleton_lens=self.singleton_lens,
            group_suffix_lens=self.group_suffix_lens,
        )

    def sliding_plan(self, window: int) -> dict[str, torch.Tensor | int]:
        """Build or fetch the bounded tail-prefix gather plan for sliding-window layers."""
        if self._sliding_cache is None:
            self._sliding_cache = {}
        cached = self._sliding_cache.get(window)
        if cached is not None:
            return cached
        device = self.cu_seqlens_self.device
        tail_budget = max(0, window - 1)
        k_runs: list[np.ndarray] = []
        k_lens: list[int] = []
        root_off = 0
        for p_len in self.group_prefix_lens:
            k_runs.append(np.arange(root_off, root_off + p_len, dtype=np.int64))
            k_lens.append(p_len)
            root_off += p_len
        for s_len in self.singleton_lens:
            k_runs.append(np.arange(root_off, root_off + s_len, dtype=np.int64))
            k_lens.append(s_len)
            root_off += s_len
        p_off = 0
        suf_off = self.n_root
        for p_len, suf_lens in zip(self.group_prefix_lens, self.group_suffix_lens, strict=True):
            tail_len = min(p_len, tail_budget)
            tail_start = p_off + p_len - tail_len
            for c_len in suf_lens:
                if tail_len > 0:
                    k_runs.append(np.arange(tail_start, p_off + p_len, dtype=np.int64))
                k_runs.append(np.arange(suf_off, suf_off + c_len, dtype=np.int64))
                k_lens.append(tail_len + c_len)
                suf_off += c_len
            p_off += p_len
        k_index = torch.from_numpy(np.concatenate(k_runs)).to(device, non_blocking=True)
        cu_k = torch.tensor([0, *np.cumsum(k_lens).tolist()], dtype=torch.int32).to(device, non_blocking=True)
        built: dict[str, torch.Tensor | int] = {
            "k_index": k_index,
            "cu_seqlens_k": cu_k,
            "max_seqlen_k": max(k_lens),
        }
        self._sliding_cache[window] = built
        return built


def build_shared_prefix_attention_plan(
    groups: Sequence[tuple[int, Sequence[int]]],
    singletons: Sequence[int] = (),
    *,
    device: torch.device | None = None,
) -> SharedPrefixAttentionPlan:
    """Build a zero-gather contiguous-slice varlen plan from host group and singleton lengths."""
    group_prefix_lens = tuple(int(p) for p, _ in groups)
    group_suffix_lens = tuple(tuple(int(c) for c in cs) for _, cs in groups)
    singleton_lens = tuple(int(s) for s in singletons)

    n_shared_root = sum(group_prefix_lens)
    n_root = n_shared_root + sum(singleton_lens)
    flat_suf_lens = [c for cs in group_suffix_lens for c in cs]
    n_total = n_root + sum(flat_suf_lens)

    self_lens = [*group_prefix_lens, *singleton_lens, *flat_suf_lens]
    cu_self = torch.tensor([0, *np.cumsum(self_lens).tolist()], dtype=torch.int32)
    cross_q_lens = [sum(cs) for cs in group_suffix_lens]
    cu_q_cross = torch.tensor([0, *np.cumsum(cross_q_lens).tolist()], dtype=torch.int32)
    cu_k_cross = torch.tensor([0, *np.cumsum(group_prefix_lens).tolist()], dtype=torch.int32)

    max_path_len = max(
        [*(p + c for p, cs in zip(group_prefix_lens, group_suffix_lens, strict=True) for c in cs), *singleton_lens],
        default=0,
    )

    first_suf_node = len(group_prefix_lens) + len(singleton_lens)
    eff_self_seq_parts: list[np.ndarray] = []
    eff_self_pos_parts: list[np.ndarray] = []
    eff_cross_seq_parts: list[np.ndarray] = []
    eff_cross_pos_parts: list[np.ndarray] = []
    node_idx = first_suf_node
    for g_idx, cs in enumerate(group_suffix_lens):
        g_pos = 0
        for c_len in cs:
            eff_self_seq_parts.append(np.full(c_len, node_idx, dtype=np.int64))
            eff_self_pos_parts.append(np.arange(c_len, dtype=np.int64))
            eff_cross_seq_parts.append(np.full(c_len, g_idx, dtype=np.int64))
            eff_cross_pos_parts.append(np.arange(g_pos, g_pos + c_len, dtype=np.int64))
            node_idx += 1
            g_pos += c_len

    empty_i64 = torch.empty(0, dtype=torch.int64)
    plan = SharedPrefixAttentionPlan(
        n_shared_root=n_shared_root,
        n_root=n_root,
        n_total=n_total,
        cu_seqlens_self=cu_self,
        max_seqlen_self=max(self_lens, default=0),
        cu_seqlens_q_cross=cu_q_cross,
        cu_seqlens_k_cross=cu_k_cross,
        max_seqlen_q_cross=max(cross_q_lens, default=0),
        max_seqlen_k_cross=max(group_prefix_lens, default=0),
        max_path_len=max_path_len,
        eff_self_seq=torch.from_numpy(np.concatenate(eff_self_seq_parts)) if eff_self_seq_parts else empty_i64,
        eff_self_pos=torch.from_numpy(np.concatenate(eff_self_pos_parts)) if eff_self_pos_parts else empty_i64,
        eff_cross_seq=torch.from_numpy(np.concatenate(eff_cross_seq_parts)) if eff_cross_seq_parts else empty_i64,
        eff_cross_pos=torch.from_numpy(np.concatenate(eff_cross_pos_parts)) if eff_cross_pos_parts else empty_i64,
        group_prefix_lens=group_prefix_lens,
        singleton_lens=singleton_lens,
        group_suffix_lens=group_suffix_lens,
    )
    return plan.to(device) if device is not None else plan


def _register_shared_prefix_custom_ops():
    if not (hasattr(torch.ops, "halo") and hasattr(torch.ops.halo, "shared_prefix_flash_fwd")):

        @torch.library.custom_op("halo::shared_prefix_flash_fwd", mutates_args=())
        def _sp_flash_fwd(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            cu_self: torch.Tensor,
            cu_q_cross: torch.Tensor,
            cu_k_cross: torch.Tensor,
            max_self: int,
            max_q_cross: int,
            max_k_cross: int,
            n_shared_root: int,
            n_root: int,
            scaling: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            o_self, lse_self, rng1, phil1, _ = torch.ops.aten._flash_attention_forward(
                q, k, v, cu_self, cu_self, max_self, max_self, 0.0, True, False, scale=scaling
            )
            o_cross, lse_cross, rng2, phil2, _ = torch.ops.aten._flash_attention_forward(
                q[n_root:],
                k[:n_shared_root],
                v[:n_shared_root],
                cu_q_cross,
                cu_k_cross,
                max_q_cross,
                max_k_cross,
                0.0,
                False,
                False,
                scale=scaling,
            )
            _online_lse_merge_inplace(o_self[n_root:], o_cross, lse_self[:, n_root:], lse_cross)
            return o_self, lse_self, lse_cross, rng1, phil1, rng2, phil2

        @_sp_flash_fwd.register_fake
        def _sp_flash_fwd_fake(
            q,
            k,
            v,
            cu_self,
            cu_q_cross,
            cu_k_cross,
            max_self,
            max_q_cross,
            max_k_cross,
            n_shared_root,
            n_root,
            scaling,
        ):
            t_tot, h_q, _ = q.shape
            n_suf = t_tot - n_root
            z = q.new_empty((), dtype=torch.int64)
            return (
                torch.empty_like(q),
                q.new_empty((h_q, t_tot), dtype=torch.float32),
                q.new_empty((h_q, n_suf), dtype=torch.float32),
                z,
                z,
                z,
                z,
            )

    if not (hasattr(torch.ops, "halo") and hasattr(torch.ops.halo, "shared_prefix_eff_fwd")):

        @torch.library.custom_op("halo::shared_prefix_eff_fwd", mutates_args=())
        def _sp_eff_fwd(
            q: torch.Tensor,
            k_exp: torch.Tensor,
            v_exp: torch.Tensor,
            cu_self: torch.Tensor,
            cu_q_cross: torch.Tensor,
            cu_k_cross: torch.Tensor,
            eff_self_seq: torch.Tensor,
            eff_self_pos: torch.Tensor,
            eff_cross_seq: torch.Tensor,
            eff_cross_pos: torch.Tensor,
            max_self: int,
            max_q_cross: int,
            max_k_cross: int,
            n_shared_root: int,
            n_root: int,
            scaling: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            o_self, lse_self, rng1, phil1, _, _ = torch.ops.aten._efficient_attention_forward(
                q.unsqueeze(0),
                k_exp.unsqueeze(0),
                v_exp.unsqueeze(0),
                None,
                cu_self,
                cu_self,
                max_self,
                max_self,
                0.0,
                1,
                True,
                scale=scaling,
            )
            o_self = o_self[0]
            o_cross, lse_cross, rng2, phil2, _, _ = torch.ops.aten._efficient_attention_forward(
                q[n_root:].unsqueeze(0),
                k_exp[:n_shared_root].unsqueeze(0),
                v_exp[:n_shared_root].unsqueeze(0),
                None,
                cu_q_cross,
                cu_k_cross,
                max_q_cross,
                max_k_cross,
                0.0,
                0,
                True,
                scale=scaling,
            )
            o_cross = o_cross[0]
            lse_self_t = lse_self.transpose(1, 2).contiguous()
            lse_cross_t = lse_cross.transpose(1, 2).contiguous()
            lse_s = lse_self_t[eff_self_seq, eff_self_pos]
            lse_c = lse_cross_t[eff_cross_seq, eff_cross_pos]
            lse_merged = torch.logaddexp(lse_s, lse_c)
            w_self = torch.sigmoid(lse_s - lse_c).unsqueeze(-1)
            o_self[n_root:] = torch.lerp(o_cross.float(), o_self[n_root:].float(), w_self).to(o_self.dtype)
            lse_self_t[eff_self_seq, eff_self_pos] = lse_merged
            lse_cross_t[eff_cross_seq, eff_cross_pos] = lse_merged
            lse_self_final = lse_self_t.transpose(1, 2).contiguous()
            lse_cross_final = lse_cross_t.transpose(1, 2).contiguous()
            return o_self, lse_self_final, lse_cross_final, rng1, phil1, rng2, phil2

        @_sp_eff_fwd.register_fake
        def _sp_eff_fwd_fake(
            q,
            k_exp,
            v_exp,
            cu_self,
            cu_q_cross,
            cu_k_cross,
            eff_self_seq,
            eff_self_pos,
            eff_cross_seq,
            eff_cross_pos,
            max_self,
            max_q_cross,
            max_k_cross,
            n_shared_root,
            n_root,
            scaling,
        ):
            h_q = q.shape[1]
            n_seq_s = cu_self.shape[0] - 1
            n_seq_c = cu_q_cross.shape[0] - 1
            z = q.new_empty((), dtype=torch.int64)
            return (
                torch.empty_like(q),
                q.new_empty((n_seq_s, h_q, max_self), dtype=torch.float32),
                q.new_empty((n_seq_c, h_q, max_q_cross), dtype=torch.float32),
                z,
                z,
                z,
                z,
            )

    return torch.ops.halo.shared_prefix_flash_fwd.default, torch.ops.halo.shared_prefix_eff_fwd.default


_SHARED_PREFIX_FLASH_FWD_OP, _SHARED_PREFIX_EFF_FWD_OP = _register_shared_prefix_custom_ops()


class _SharedPrefixFlashAttnFn(torch.autograd.Function):
    """Two-pass varlen FlashAttention with online-LSE merge and exact zero-d_lse backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_self: torch.Tensor,
        cu_q_cross: torch.Tensor,
        cu_k_cross: torch.Tensor,
        max_self: int,
        max_q_cross: int,
        max_k_cross: int,
        n_shared_root: int,
        n_root: int,
        scaling: float,
    ) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        o_self, lse_self, lse_cross, rng1, phil1, rng2, phil2 = _SHARED_PREFIX_FLASH_FWD_OP(
            q,
            k,
            v,
            cu_self,
            cu_q_cross,
            cu_k_cross,
            int(max_self),
            int(max_q_cross),
            int(max_k_cross),
            int(n_shared_root),
            int(n_root),
            float(scaling),
        )
        ctx.save_for_backward(
            q, k, v, o_self, lse_self, lse_cross, cu_self, cu_q_cross, cu_k_cross, rng1, phil1, rng2, phil2
        )
        ctx.params = (max_self, max_q_cross, max_k_cross, n_shared_root, n_root, scaling)
        return o_self

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, o_final, lse_final, lse_merged_suf, cu_self, cu_q_cross, cu_k_cross, rng1, phil1, rng2, phil2 = (
            ctx.saved_tensors
        )
        max_self, max_q_cross, max_k_cross, n_shared_root, n_root, scaling = ctx.params
        grad_out = grad_out.contiguous()
        dq1, dk1, dv1 = torch.ops.aten._flash_attention_backward(
            grad_out,
            q,
            k,
            v,
            o_final,
            lse_final,
            cu_self,
            cu_self,
            max_self,
            max_self,
            0.0,
            True,
            rng1,
            phil1,
            scale=scaling,
        )
        dq2, dk2, dv2 = torch.ops.aten._flash_attention_backward(
            grad_out[n_root:],
            q[n_root:],
            k[:n_shared_root],
            v[:n_shared_root],
            o_final[n_root:],
            lse_merged_suf,
            cu_q_cross,
            cu_k_cross,
            max_q_cross,
            max_k_cross,
            0.0,
            False,
            rng2,
            phil2,
            scale=scaling,
        )
        dq1[n_root:].add_(dq2)
        dk1[:n_shared_root].add_(dk2)
        dv1[:n_shared_root].add_(dv2)
        return dq1, dk1, dv1, None, None, None, None, None, None, None, None, None


class _SharedPrefixEfficientAttnFn(torch.autograd.Function):
    """Two-pass varlen Memory-Efficient Attention for fp32 and head_dim > 256 (e.g. Gemma 4)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_self: torch.Tensor,
        cu_q_cross: torch.Tensor,
        cu_k_cross: torch.Tensor,
        eff_self_seq: torch.Tensor,
        eff_self_pos: torch.Tensor,
        eff_cross_seq: torch.Tensor,
        eff_cross_pos: torch.Tensor,
        max_self: int,
        max_q_cross: int,
        max_k_cross: int,
        n_shared_root: int,
        n_root: int,
        scaling: float,
    ) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        h_q, h_kv = q.shape[1], k.shape[1]
        rep = h_q // h_kv
        k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v

        o_self, lse_self_final, lse_cross_final, rng1, phil1, rng2, phil2 = _SHARED_PREFIX_EFF_FWD_OP(
            q,
            k_exp,
            v_exp,
            cu_self,
            cu_q_cross,
            cu_k_cross,
            eff_self_seq,
            eff_self_pos,
            eff_cross_seq,
            eff_cross_pos,
            int(max_self),
            int(max_q_cross),
            int(max_k_cross),
            int(n_shared_root),
            int(n_root),
            float(scaling),
        )

        ctx.save_for_backward(
            q,
            k_exp,
            v_exp,
            o_self,
            lse_self_final,
            lse_cross_final,
            cu_self,
            cu_q_cross,
            cu_k_cross,
            rng1,
            phil1,
            rng2,
            phil2,
        )
        ctx.params = (max_self, max_q_cross, max_k_cross, n_shared_root, n_root, scaling, h_kv, rep)
        return o_self

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            q,
            k_exp,
            v_exp,
            o_final,
            lse_self_final,
            lse_cross_final,
            cu_self,
            cu_q_cross,
            cu_k_cross,
            rng1,
            phil1,
            rng2,
            phil2,
        ) = ctx.saved_tensors
        max_self, max_q_cross, max_k_cross, n_shared_root, n_root, scaling, h_kv, rep = ctx.params
        grad_out = grad_out.contiguous()
        dq1, dk1_exp, dv1_exp, _ = torch.ops.aten._efficient_attention_backward(
            grad_out.unsqueeze(0),
            q.unsqueeze(0),
            k_exp.unsqueeze(0),
            v_exp.unsqueeze(0),
            None,
            o_final.unsqueeze(0),
            cu_self,
            cu_self,
            max_self,
            max_self,
            lse_self_final,
            0.0,
            rng1,
            phil1,
            1,
            False,
            scale=scaling,
        )
        dq2, dk2_exp, dv2_exp, _ = torch.ops.aten._efficient_attention_backward(
            grad_out[n_root:].unsqueeze(0),
            q[n_root:].unsqueeze(0),
            k_exp[:n_shared_root].unsqueeze(0),
            v_exp[:n_shared_root].unsqueeze(0),
            None,
            o_final[n_root:].unsqueeze(0),
            cu_q_cross,
            cu_k_cross,
            max_q_cross,
            max_k_cross,
            lse_cross_final,
            0.0,
            rng2,
            phil2,
            0,
            False,
            scale=scaling,
        )
        dq = dq1[0]
        dq[n_root:].add_(dq2[0])
        dk_exp = dk1_exp[0]
        dv_exp = dv1_exp[0]
        dk_exp[:n_shared_root].add_(dk2_exp[0])
        dv_exp[:n_shared_root].add_(dv2_exp[0])
        if rep > 1:
            n_total, _, head_dim = q.shape
            dk = dk_exp.view(n_total, h_kv, rep, head_dim).float().sum(dim=2).to(q.dtype)
            dv = dv_exp.view(n_total, h_kv, rep, head_dim).float().sum(dim=2).to(q.dtype)
        else:
            dk, dv = dk_exp, dv_exp
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None, None


class _SharedPrefixSlidingFlashFn(torch.autograd.Function):
    """Varlen sliding-window attention over tail-gathered prefix keys."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k_gathered: torch.Tensor,
        v_gathered: torch.Tensor,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        max_q: int,
        max_k: int,
        window_left: int,
        scaling: float,
    ) -> torch.Tensor:
        q = q.contiguous()
        k_gathered = k_gathered.contiguous()
        v_gathered = v_gathered.contiguous()
        out, lse, rng, phil, _ = torch.ops.aten._flash_attention_forward(
            q,
            k_gathered,
            v_gathered,
            cu_q,
            cu_k,
            max_q,
            max_k,
            0.0,
            True,
            False,
            scale=scaling,
            window_size_left=window_left,
            window_size_right=0,
        )
        ctx.save_for_backward(q, k_gathered, v_gathered, out, lse, cu_q, cu_k, rng, phil)
        ctx.params = (max_q, max_k, window_left, scaling)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k_gathered, v_gathered, out, lse, cu_q, cu_k, rng, phil = ctx.saved_tensors
        max_q, max_k, window_left, scaling = ctx.params
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(),
            q,
            k_gathered,
            v_gathered,
            out,
            lse,
            cu_q,
            cu_k,
            max_q,
            max_k,
            0.0,
            True,
            rng,
            phil,
            scale=scaling,
            window_size_left=window_left,
            window_size_right=0,
        )
        return dq, dk, dv, None, None, None, None, None, None


def _eager_block_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    scaling: float,
    sliding_window: int | None = None,
    s_aux: torch.Tensor | None = None,
    softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 eager attention returning (out [Nq, H, D], lse [H, Nq])."""
    h_q, h_kv = q.shape[1], k.shape[1]
    rep = h_q // h_kv
    k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
    v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v

    qf = q.transpose(0, 1).float()
    kf = k_exp.transpose(0, 1).float()
    vf = v_exp.transpose(0, 1).float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scaling
    if softcap is not None:
        scores = torch.tanh(scores / softcap) * softcap
    nq, nk = qf.shape[1], kf.shape[1]
    if is_causal:
        offset = nk - nq
        q_pos = torch.arange(nq, device=q.device)[:, None] + offset
        k_pos = torch.arange(nk, device=q.device)[None, :]
        mask = k_pos > q_pos
        if sliding_window is not None:
            mask = mask | ((q_pos - k_pos) >= sliding_window)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    if s_aux is not None:
        sink = s_aux.float().view(h_q, 1, 1).expand(h_q, nq, 1)
        scores_with_sink = torch.cat([scores, sink], dim=-1)
        lse = torch.logsumexp(scores_with_sink, dim=-1)
        probs = torch.exp(scores - lse.unsqueeze(-1))
    else:
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, vf).transpose(0, 1).to(q.dtype)
    return out, lse


def _shared_prefix_eager_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: SharedPrefixAttentionPlan,
    *,
    scaling: float,
    sliding_window: int | None = None,
    s_aux: torch.Tensor | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    """Exact online-LSE shared-prefix attention in eager fp32 for CPU tests and unsupported kernels."""
    use_window = sliding_window is not None and sliding_window < plan.max_path_len
    outs: list[torch.Tensor] = []
    root_off = 0
    for p_len in plan.group_prefix_lens:
        o_p, _ = _eager_block_attn(
            q[root_off : root_off + p_len],
            k[root_off : root_off + p_len],
            v[root_off : root_off + p_len],
            is_causal=True,
            scaling=scaling,
            sliding_window=sliding_window if use_window else None,
            s_aux=s_aux,
            softcap=softcap,
        )
        outs.append(o_p)
        root_off += p_len
    for s_len in plan.singleton_lens:
        o_s, _ = _eager_block_attn(
            q[root_off : root_off + s_len],
            k[root_off : root_off + s_len],
            v[root_off : root_off + s_len],
            is_causal=True,
            scaling=scaling,
            sliding_window=sliding_window if use_window else None,
            s_aux=s_aux,
            softcap=softcap,
        )
        outs.append(o_s)
        root_off += s_len
    p_off = 0
    suf_off = plan.n_root
    for p_len, suf_lens in zip(plan.group_prefix_lens, plan.group_suffix_lens, strict=True):
        k_pre = k[p_off : p_off + p_len]
        v_pre = v[p_off : p_off + p_len]
        for c_len in suf_lens:
            q_s = q[suf_off : suf_off + c_len]
            k_s = k[suf_off : suf_off + c_len]
            v_s = v[suf_off : suf_off + c_len]
            if use_window:
                tail_len = min(p_len, max(0, sliding_window - 1))
                k_cat = torch.cat([k_pre[p_len - tail_len :], k_s], dim=0) if tail_len > 0 else k_s
                v_cat = torch.cat([v_pre[p_len - tail_len :], v_s], dim=0) if tail_len > 0 else v_s
                o_s, _ = _eager_block_attn(
                    q_s,
                    k_cat,
                    v_cat,
                    is_causal=True,
                    scaling=scaling,
                    sliding_window=sliding_window,
                    s_aux=s_aux,
                    softcap=softcap,
                )
                outs.append(o_s)
            else:
                o_self, lse_self = _eager_block_attn(
                    q_s, k_s, v_s, is_causal=True, scaling=scaling, s_aux=s_aux, softcap=softcap
                )
                o_cross, lse_cross = _eager_block_attn(
                    q_s, k_pre, v_pre, is_causal=False, scaling=scaling, s_aux=None, softcap=softcap
                )
                w_self = torch.sigmoid(lse_self - lse_cross).transpose(0, 1).unsqueeze(-1)
                o_merged = torch.lerp(o_cross.float(), o_self.float(), w_self).to(q.dtype)
                outs.append(o_merged)
            suf_off += c_len
        p_off += p_len
    return torch.cat(outs, dim=0)


def shared_prefix_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    plan: SharedPrefixAttentionPlan,
    *,
    scaling: float | None = None,
    sliding_window: int | None = None,
    s_aux: torch.Tensor | None = None,
    softcap: float | None = None,
) -> tuple[torch.Tensor, None]:
    """Compute exact zero-duplication shared-prefix attention on [1, H, N_total, D] inputs."""
    q = query[0].transpose(0, 1)
    k = key[0].transpose(0, 1)
    v = value[0].transpose(0, 1)
    head_dim = q.shape[-1]
    scale = head_dim**-0.5 if scaling is None else float(scaling)

    if plan.cu_seqlens_self.device != q.device:
        plan = plan.to(q.device)

    use_window = sliding_window is not None and sliding_window < plan.max_path_len
    if q.is_cuda and s_aux is None and softcap is None:
        can_flash = q.dtype in (torch.bfloat16, torch.float16) and head_dim <= _FLASH_MAX_HEAD_DIM
        if use_window and can_flash:
            sp = plan.sliding_plan(sliding_window)
            k_g = _GatherTokensFP32.apply(k, sp["k_index"], 0)
            v_g = _GatherTokensFP32.apply(v, sp["k_index"], 0)
            out = _SharedPrefixSlidingFlashFn.apply(
                q,
                k_g,
                v_g,
                plan.cu_seqlens_self,
                sp["cu_seqlens_k"],
                plan.max_seqlen_self,
                sp["max_seqlen_k"],
                sliding_window - 1,
                scale,
            )
            return out.unsqueeze(0), None
        if not use_window and can_flash:
            out = _SharedPrefixFlashAttnFn.apply(
                q,
                k,
                v,
                plan.cu_seqlens_self,
                plan.cu_seqlens_q_cross,
                plan.cu_seqlens_k_cross,
                plan.max_seqlen_self,
                plan.max_seqlen_q_cross,
                plan.max_seqlen_k_cross,
                plan.n_shared_root,
                plan.n_root,
                scale,
            )
            return out.unsqueeze(0), None
        if not use_window:
            out = _SharedPrefixEfficientAttnFn.apply(
                q,
                k,
                v,
                plan.cu_seqlens_self,
                plan.cu_seqlens_q_cross,
                plan.cu_seqlens_k_cross,
                plan.eff_self_seq,
                plan.eff_self_pos,
                plan.eff_cross_seq,
                plan.eff_cross_pos,
                plan.max_seqlen_self,
                plan.max_seqlen_q_cross,
                plan.max_seqlen_k_cross,
                plan.n_shared_root,
                plan.n_root,
                scale,
            )
            return out.unsqueeze(0), None

    out = _shared_prefix_eager_attention(
        q,
        k,
        v,
        plan,
        scaling=scale,
        sliding_window=sliding_window if use_window else None,
        s_aux=s_aux,
        softcap=softcap,
    )
    return out.unsqueeze(0), None


@dataclass(frozen=True)
class SharedPrefixBatch:
    """Packed 1-row [1, N_total] backbone inputs, tree attention plan, and per-row completion scoring maps."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    plan: SharedPrefixAttentionPlan
    hidden_index: torch.Tensor
    target_ids: torch.Tensor
    row_widths: list[int]
    original_tokens: int
    packed_tokens: int


def _longest_common_prefix_len(arrays: Sequence[np.ndarray], limit: int) -> int:
    if len(arrays) < 2 or limit <= 0:
        return 0
    ref = arrays[0][:limit]
    lcp = limit
    for arr in arrays[1:]:
        diff = np.flatnonzero(arr[:lcp] != ref[:lcp])
        if diff.size:
            lcp = int(diff[0])
            if lcp == 0:
                return 0
    return lcp


def _assemble_packed_batch(
    flat_ids_gpu: torch.Tensor,
    groups_spec: list[tuple[int, list[tuple[int, int, int, int, int]]]],
    singletons_spec: list[tuple[int, int, int, int]],
    num_rows: int,
    device: torch.device,
) -> SharedPrefixBatch:
    """Build GPU packed input_ids, position_ids, attention plan, hidden_index, and target_ids from host specs.

    Each group entry is (prefix_len, [(orig_row, row_flat_start, row_len, comp_width, suffix_len), ...]).
    Each singleton entry is (orig_row, row_flat_start, row_len, comp_width).
    """
    source_parts: list[np.ndarray] = []
    pos_parts: list[np.ndarray] = []
    plan_groups: list[tuple[int, list[int]]] = []
    plan_singletons: list[int] = []

    row_hidden_indices: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * num_rows
    row_target_sources: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * num_rows
    row_widths: list[int] = [0] * num_rows

    root_starts: list[int] = []
    cursor = 0
    original_tokens = 0
    for p_len, members in groups_spec:
        root_starts.append(cursor)
        first_flat_start = members[0][1]
        source_parts.append(np.arange(first_flat_start, first_flat_start + p_len, dtype=np.int64))
        pos_parts.append(np.arange(p_len, dtype=np.int64))
        cursor += p_len
        plan_groups.append((p_len, [m[4] for m in members]))

    for orig_row, flat_start, row_len, comp_width in singletons_spec:
        source_parts.append(np.arange(flat_start, flat_start + row_len, dtype=np.int64))
        pos_parts.append(np.arange(row_len, dtype=np.int64))
        plan_singletons.append(row_len)
        scored_width = min(comp_width, max(0, row_len - 1))
        if scored_width > 0:
            row_hidden_indices[orig_row] = np.arange(
                cursor + row_len - 1 - scored_width, cursor + row_len - 1, dtype=np.int64
            )
            row_target_sources[orig_row] = np.arange(
                flat_start + row_len - scored_width, flat_start + row_len, dtype=np.int64
            )
        row_widths[orig_row] = scored_width
        cursor += row_len
        original_tokens += row_len

    for g_idx, (p_len, members) in enumerate(groups_spec):
        root_end_pos = root_starts[g_idx] + p_len - 1
        for orig_row, flat_start, row_len, comp_width, suf_len in members:
            source_parts.append(np.arange(flat_start + p_len, flat_start + row_len, dtype=np.int64))
            pos_parts.append(np.arange(p_len, row_len, dtype=np.int64))
            scored_width = min(comp_width, max(0, row_len - 1))
            if scored_width > 0:
                start_in_row = row_len - scored_width
                hid_in_row = np.arange(start_in_row - 1, row_len - 1, dtype=np.int64)
                packed_hid = np.where(
                    hid_in_row < p_len,
                    root_starts[g_idx] + hid_in_row,
                    cursor + (hid_in_row - p_len),
                )
                row_hidden_indices[orig_row] = packed_hid
                row_target_sources[orig_row] = np.arange(
                    flat_start + start_in_row, flat_start + row_len, dtype=np.int64
                )
            else:
                # Keep a 0-width marker untouched; caller handles widths >= 1 if needed.
                _ = root_end_pos
            row_widths[orig_row] = scored_width
            cursor += suf_len
            original_tokens += row_len

    source_t = torch.from_numpy(np.concatenate(source_parts)).to(device, non_blocking=True)
    pos_t = torch.from_numpy(np.concatenate(pos_parts)).unsqueeze(0).to(device, non_blocking=True)
    non_empty_hid = [arr for arr in row_hidden_indices if arr.size > 0]
    non_empty_tgt = [arr for arr in row_target_sources if arr.size > 0]
    if non_empty_hid:
        hid_t = torch.from_numpy(np.concatenate(non_empty_hid)).to(device, non_blocking=True)
        tgt_src_t = torch.from_numpy(np.concatenate(non_empty_tgt)).to(device, non_blocking=True)
        target_ids = flat_ids_gpu.index_select(0, tgt_src_t)
    else:
        hid_t = torch.empty(0, dtype=torch.int64, device=device)
        target_ids = torch.empty(0, dtype=flat_ids_gpu.dtype, device=device)

    plan = build_shared_prefix_attention_plan(plan_groups, plan_singletons, device=device)
    packed_ids = flat_ids_gpu.index_select(0, source_t).unsqueeze(0)
    return SharedPrefixBatch(
        input_ids=packed_ids,
        position_ids=pos_t,
        plan=plan,
        hidden_index=hid_t,
        target_ids=target_ids,
        row_widths=row_widths,
        original_tokens=original_tokens,
        packed_tokens=cursor,
    )


def pack_shared_prefix_rows(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    completion_widths: Sequence[int],
    *,
    spans: Sequence[tuple[int, int]] | None = None,
    min_prefix_len: int | None = None,
) -> SharedPrefixBatch | None:
    """Group rows sharing a prefix >= min_prefix_len into a zero-duplication SharedPrefixBatch."""
    min_prefix = min_shared_prefix_length(min_prefix_len)
    num_rows, width = input_ids.shape
    if num_rows < 2 or width <= min_prefix:
        return None
    device = input_ids.device

    ids_cpu = input_ids.detach().cpu().numpy()
    if spans is None:
        if attention_mask is None:
            row_spans = [(0, width) for _ in range(num_rows)]
        else:
            mask_cpu = attention_mask.detach().cpu().numpy().astype(bool)
            row_spans = []
            for i in range(num_rows):
                nz = np.flatnonzero(mask_cpu[i])
                if nz.size == 0:
                    return None
                lo, hi = int(nz[0]), int(nz[-1]) + 1
                if int(nz.size) != hi - lo:
                    return None
                row_spans.append((lo, hi))
    else:
        row_spans = list(spans)

    row_tokens = [ids_cpu[i, lo:hi] for i, (lo, hi) in enumerate(row_spans)]
    row_lens = [hi - lo for lo, hi in row_spans]
    prompt_lens = [max(0, r_len - int(cw)) for r_len, cw in zip(row_lens, completion_widths, strict=True)]

    exact_buckets: dict[bytes, list[int]] = {}
    ungrouped: list[int] = []
    for i in range(num_rows):
        p_len = prompt_lens[i]
        suf_len = row_lens[i] - p_len
        if p_len >= min_prefix and suf_len >= 1:
            key = row_tokens[i][:p_len].tobytes()
            exact_buckets.setdefault(key, []).append(i)
        else:
            ungrouped.append(i)

    groups_spec: list[tuple[int, list[tuple[int, int, int, int, int]]]] = []
    for members in exact_buckets.values():
        if len(members) >= 2:
            p_len = prompt_lens[members[0]]
            groups_spec.append(
                (
                    p_len,
                    [
                        (i, i * width + row_spans[i][0], row_lens[i], int(completion_widths[i]), row_lens[i] - p_len)
                        for i in members
                    ],
                )
            )
        else:
            ungrouped.extend(members)

    # Secondary pass: group remaining rows sharing at least min_prefix leading prompt tokens.
    seed_buckets: dict[bytes, list[int]] = {}
    singletons_rows: list[int] = []
    for i in ungrouped:
        if prompt_lens[i] >= min_prefix and row_lens[i] > min_prefix:
            seed_key = row_tokens[i][:min_prefix].tobytes()
            seed_buckets.setdefault(seed_key, []).append(i)
        else:
            singletons_rows.append(i)

    for members in seed_buckets.values():
        if len(members) < 2:
            singletons_rows.extend(members)
            continue
        limit = min(min(prompt_lens[i], row_lens[i] - 1) for i in members)
        lcp = _longest_common_prefix_len([row_tokens[i] for i in members], limit)
        if lcp >= min_prefix:
            groups_spec.append(
                (
                    lcp,
                    [
                        (i, i * width + row_spans[i][0], row_lens[i], int(completion_widths[i]), row_lens[i] - lcp)
                        for i in members
                    ],
                )
            )
        else:
            singletons_rows.extend(members)

    if not groups_spec:
        return None

    singletons_spec = [
        (i, i * width + row_spans[i][0], row_lens[i], int(completion_widths[i])) for i in singletons_rows
    ]
    return _assemble_packed_batch(input_ids.reshape(-1), groups_spec, singletons_spec, num_rows, device)


def build_shared_prefix_batch_from_host_groups(
    input_ids: torch.Tensor,
    groups: Sequence[tuple[int, Sequence[tuple[int, int, int, int]]]],
    singletons: Sequence[tuple[int, int, int, int]] = (),
) -> SharedPrefixBatch:
    """Zero-sync packer when host group geometry is already known (e.g. collator metadata or known G-groups).

    Each group is (prefix_len, [(orig_row, row_lo, row_hi, comp_width), ...]).
    Each singleton is (orig_row, row_lo, row_hi, comp_width).
    """
    num_rows, width = input_ids.shape
    device = input_ids.device
    groups_spec = [
        (
            p_len,
            [
                (orig_row, orig_row * width + lo, hi - lo, comp_width, (hi - lo) - p_len)
                for orig_row, lo, hi, comp_width in members
            ],
        )
        for p_len, members in groups
    ]
    singletons_spec = [
        (orig_row, orig_row * width + lo, hi - lo, comp_width) for orig_row, lo, hi, comp_width in singletons
    ]
    return _assemble_packed_batch(input_ids.reshape(-1), groups_spec, singletons_spec, num_rows, device)


def pack_preference_pairs(
    prompt_input_ids: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    chosen_input_ids: torch.Tensor,
    chosen_attention_mask: torch.Tensor,
    rejected_input_ids: torch.Tensor,
    rejected_attention_mask: torch.Tensor,
    *,
    min_prefix_len: int | None = None,
) -> SharedPrefixBatch | None:
    """Pack [chosen, rejected] preference pairs directly into 1-root / 2-branch shared-prefix trees."""
    min_prefix = min_shared_prefix_length(min_prefix_len)
    num_pairs = prompt_input_ids.size(0)
    if num_pairs == 0 or prompt_input_ids.size(1) < min_prefix:
        return None
    device = prompt_input_ids.device

    # One coalesced length read across prompt, chosen, and rejected masks.
    p_lens_t = prompt_attention_mask.bool().sum(dim=1)
    c_lens_t = chosen_attention_mask.bool().sum(dim=1)
    r_lens_t = rejected_attention_mask.bool().sum(dim=1)
    lens_cpu = torch.stack([p_lens_t, c_lens_t, r_lens_t], dim=0).cpu().tolist()
    p_lens, c_lens, r_lens = lens_cpu[0], lens_cpu[1], lens_cpu[2]

    if not any(p >= min_prefix and c >= 1 and r >= 1 for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)):
        return None

    p_width = prompt_input_ids.size(1)
    c_width = chosen_input_ids.size(1)
    r_width = rejected_input_ids.size(1)
    # Prompts are left-padded; completions are right-padded. Verify contiguous spans cheaply from flat buffers.
    flat_p = prompt_input_ids.reshape(-1)
    flat_c = chosen_input_ids.reshape(-1)
    flat_r = rejected_input_ids.reshape(-1)
    combined_flat = torch.cat([flat_p, flat_c, flat_r], dim=0)
    c_base = flat_p.numel()
    r_base = c_base + flat_c.numel()

    source_parts: list[np.ndarray] = []
    pos_parts: list[np.ndarray] = []
    plan_groups: list[tuple[int, list[int]]] = []
    plan_singletons: list[int] = []

    num_rows = 2 * num_pairs
    row_hidden_indices: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * num_rows
    row_target_sources: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * num_rows
    row_widths: list[int] = [0] * num_rows

    shared_pairs: list[tuple[int, int, int, int]] = []
    unshared_pairs: list[tuple[int, int, int, int]] = []
    for i in range(num_pairs):
        p_len, c_len, r_len = p_lens[i], c_lens[i], r_lens[i]
        if p_len >= min_prefix and c_len >= 1 and r_len >= 1:
            shared_pairs.append((i, p_len, c_len, r_len))
        else:
            unshared_pairs.append((i, p_len, c_len, r_len))

    root_starts: list[int] = []
    cursor = 0
    original_tokens = 0

    for i, p_len, c_len, r_len in shared_pairs:
        root_starts.append(cursor)
        p_start = i * p_width + (p_width - p_len)
        source_parts.append(np.arange(p_start, p_start + p_len, dtype=np.int64))
        pos_parts.append(np.arange(p_len, dtype=np.int64))
        cursor += p_len
        plan_groups.append((p_len, [c_len, r_len]))

    for i, p_len, c_len, r_len in unshared_pairs:
        p_start = i * p_width + (p_width - p_len)
        for row_idx, base, s_width, s_len in (
            (i, c_base, c_width, c_len),
            (i + num_pairs, r_base, r_width, r_len),
        ):
            total_len = p_len + s_len
            if total_len == 0:
                continue
            if p_len > 0:
                source_parts.append(np.arange(p_start, p_start + p_len, dtype=np.int64))
            if s_len > 0:
                s_start = base + i * s_width
                source_parts.append(np.arange(s_start, s_start + s_len, dtype=np.int64))
            pos_parts.append(np.arange(total_len, dtype=np.int64))
            plan_singletons.append(total_len)
            scored = min(s_len, max(0, total_len - 1))
            if scored > 0:
                s_start = base + i * s_width + (s_len - scored)
                row_hidden_indices[row_idx] = np.arange(
                    cursor + total_len - 1 - scored, cursor + total_len - 1, dtype=np.int64
                )
                row_target_sources[row_idx] = np.arange(s_start, s_start + scored, dtype=np.int64)
            row_widths[row_idx] = scored
            cursor += total_len
            original_tokens += total_len

    for g_idx, (i, p_len, c_len, r_len) in enumerate(shared_pairs):
        root_last = root_starts[g_idx] + p_len - 1
        for row_idx, base, s_width, s_len in (
            (i, c_base, c_width, c_len),
            (i + num_pairs, r_base, r_width, r_len),
        ):
            s_start = base + i * s_width
            source_parts.append(np.arange(s_start, s_start + s_len, dtype=np.int64))
            pos_parts.append(np.arange(p_len, p_len + s_len, dtype=np.int64))
            hid = np.empty(s_len, dtype=np.int64)
            hid[0] = root_last
            if s_len > 1:
                hid[1:] = np.arange(cursor, cursor + s_len - 1, dtype=np.int64)
            row_hidden_indices[row_idx] = hid
            row_target_sources[row_idx] = np.arange(s_start, s_start + s_len, dtype=np.int64)
            row_widths[row_idx] = s_len
            cursor += s_len
            original_tokens += p_len + s_len

    source_t = torch.from_numpy(np.concatenate(source_parts)).to(device, non_blocking=True)
    pos_t = torch.from_numpy(np.concatenate(pos_parts)).unsqueeze(0).to(device, non_blocking=True)
    non_empty_hid = [arr for arr in row_hidden_indices if arr.size > 0]
    non_empty_tgt = [arr for arr in row_target_sources if arr.size > 0]
    if non_empty_hid:
        hid_t = torch.from_numpy(np.concatenate(non_empty_hid)).to(device, non_blocking=True)
        tgt_src_t = torch.from_numpy(np.concatenate(non_empty_tgt)).to(device, non_blocking=True)
        target_ids = combined_flat.index_select(0, tgt_src_t)
    else:
        hid_t = torch.empty(0, dtype=torch.int64, device=device)
        target_ids = torch.empty(0, dtype=prompt_input_ids.dtype, device=device)

    plan = build_shared_prefix_attention_plan(plan_groups, plan_singletons, device=device)
    packed_ids = combined_flat.index_select(0, source_t).unsqueeze(0)
    return SharedPrefixBatch(
        input_ids=packed_ids,
        position_ids=pos_t,
        plan=plan,
        hidden_index=hid_t,
        target_ids=target_ids,
        row_widths=row_widths,
        original_tokens=original_tokens,
        packed_tokens=cursor,
    )


def gather_hidden_fp32(hidden_1ntd: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Select [M, H] rows from [1, N, H] hidden states, accumulating shared-token gradients in fp32."""
    return _GatherTokensFP32.apply(hidden_1ntd[0], index, 0)


def shared_prefix_backbone_mask(model_config) -> dict[str, None] | torch.Tensor:
    """Bypass transformers' O(N^2) dense causal mask builder and packed-sequence host sync."""
    layer_types = getattr(model_config, "layer_types", None)
    if layer_types:
        return dict.fromkeys(set(layer_types), None)
    return torch.empty((1, 1, 1, 1), dtype=torch.bool)


@dataclass(frozen=True)
class ChunkedHeadStats:
    """Differentiable per-token log-probs plus optional detached head diagnostics without [N, V] logits."""

    logprobs: torch.Tensor
    entropy: torch.Tensor | None = None
    mean_logits: torch.Tensor | None = None
    is_top1: torch.Tensor | None = None
    log_sum_sq_probs: torch.Tensor | None = None


@torch.no_grad()
def _logprobs_and_stats_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    temperature: float,
    logit_scale: float | None,
    softcap: float | None,
    compute_entropy: bool,
    compute_mean_logits: bool,
    compute_is_top1: bool,
    compute_log_sum_sq_probs: bool,
    low_rank: Sequence[LowRankDelta],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows = hidden.shape[0]
    vocab_size = weight.shape[0]
    inv_t = 1.0 / temperature
    bias_fp32 = _tile_bias(bias)
    device = hidden.device

    logprobs = torch.empty((n_rows,), device=device, dtype=torch.float32)
    log_z = torch.empty((n_rows,), device=device, dtype=torch.float32)
    entropy = torch.zeros((n_rows,), device=device, dtype=torch.float32)
    mean_logits = torch.zeros((n_rows,), device=device, dtype=torch.float32)
    is_top1 = torch.zeros((n_rows,), device=device, dtype=torch.bool)
    log_sum_sq_probs = torch.zeros((n_rows,), device=device, dtype=torch.float32)

    for seq_start in range(0, n_rows, SEQ_TILE):
        seq_end = min(seq_start + SEQ_TILE, n_rows)
        n_chunk = seq_end - seq_start
        hidden_chunk = hidden[seq_start:seq_end]
        targets_chunk = _rows(targets, seq_start, seq_end)
        factors = _low_rank_factors(low_rank, seq_start, seq_end)

        max_old = torch.full((n_chunk,), float("-inf"), device=device, dtype=torch.float32)
        sum_exp = torch.zeros((n_chunk,), device=device, dtype=torch.float32)
        sum_exp_z = torch.zeros((n_chunk,), device=device, dtype=torch.float32) if compute_entropy else None
        sum_exp2 = torch.zeros((n_chunk,), device=device, dtype=torch.float32) if compute_log_sum_sq_probs else None
        sum_raw_logits = torch.zeros((n_chunk,), device=device, dtype=torch.float32) if compute_mean_logits else None
        argmax_idx = torch.zeros((n_chunk,), device=device, dtype=torch.long) if compute_is_top1 else None
        target_logit = torch.zeros((n_chunk,), device=device, dtype=torch.float32)

        for vocab_start in range(0, vocab_size, VOCAB_TILE):
            vocab_end = min(vocab_start + VOCAB_TILE, vocab_size)
            weight_chunk = weight[vocab_start:vocab_end].to(hidden_chunk.dtype)
            raw = _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end)
            head_logits, _ = _head_logits(raw, bias_fp32, vocab_start, logit_scale, softcap)
            if sum_raw_logits is not None:
                sum_raw_logits = sum_raw_logits + head_logits.sum(dim=-1)

            scaled_logits = head_logits if inv_t == 1.0 else head_logits * inv_t
            tile_max, tile_argmax = scaled_logits.max(dim=-1)
            if argmax_idx is not None:
                better = tile_max > max_old
                argmax_idx = torch.where(better, tile_argmax + vocab_start, argmax_idx)
            max_new = torch.maximum(max_old, tile_max)
            rescale = torch.exp(max_old - max_new)
            exps = torch.exp(scaled_logits - max_new.unsqueeze(-1))
            sum_exp = sum_exp * rescale + exps.sum(dim=-1)
            if sum_exp_z is not None:
                sum_exp_z = sum_exp_z * rescale + (exps * scaled_logits).sum(dim=-1)
            if sum_exp2 is not None:
                sum_exp2 = sum_exp2 * (rescale * rescale) + (exps * exps).sum(dim=-1)

            col = targets_chunk - vocab_start
            in_tile = (col >= 0) & (col < (vocab_end - vocab_start))
            picked = scaled_logits.gather(1, col.clamp(0, vocab_end - vocab_start - 1).unsqueeze(-1)).squeeze(-1)
            target_logit = target_logit + torch.where(in_tile, picked, 0.0)
            max_old = max_new

        log_z_chunk = max_old + torch.log(sum_exp)
        log_z[seq_start:seq_end] = log_z_chunk
        logprobs[seq_start:seq_end] = target_logit - log_z_chunk
        if sum_exp_z is not None:
            entropy[seq_start:seq_end] = log_z_chunk - sum_exp_z / sum_exp
        if sum_raw_logits is not None:
            mean_logits[seq_start:seq_end] = sum_raw_logits / float(vocab_size)
        if argmax_idx is not None:
            is_top1[seq_start:seq_end] = argmax_idx == targets_chunk
        if sum_exp2 is not None:
            log_sum_sq_probs[seq_start:seq_end] = 2.0 * (max_old - log_z_chunk) + torch.log(sum_exp2.clamp_min(1e-38))

    return logprobs, log_z, entropy, mean_logits, is_top1, log_sum_sq_probs


class _HeadLogprobStatsFunction(torch.autograd.Function):
    """Chunked head log-probs with detached diagnostics, reusing Halo's exact chunked backward."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: torch.Tensor | None,
        temperature: float,
        logit_scale: float | None,
        softcap: float | None,
        compute_entropy: bool,
        compute_mean_logits: bool,
        compute_is_top1: bool,
        compute_log_sum_sq_probs: bool,
        scalings: tuple[float, ...],
        *low_rank_tensors: torch.Tensor,
    ):
        low_rank = _low_rank_deltas(scalings, low_rank_tensors)
        with _autocast_off(hidden.device):
            logprobs, log_z, entropy, mean_logits, is_top1, log_sum_sq_probs = _logprobs_and_stats_forward(
                hidden,
                weight,
                targets,
                bias,
                temperature,
                logit_scale,
                softcap,
                compute_entropy,
                compute_mean_logits,
                compute_is_top1,
                compute_log_sum_sq_probs,
                low_rank,
            )
        if bias is None:
            bias = hidden.new_empty((0,))
        ctx.save_for_backward(hidden, weight, targets, bias, log_z, *low_rank_tensors)
        ctx.has_bias = bias.numel() > 0
        ctx.temperature = temperature
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.scalings = scalings
        ctx.mark_non_differentiable(entropy, mean_logits, is_top1, log_sum_sq_probs)
        return logprobs, entropy, mean_logits, is_top1, log_sum_sq_probs

    @staticmethod
    def backward(ctx, grad_logprobs, _g_ent, _g_mean, _g_top1, _g_sq):
        hidden, weight, targets, bias, log_z, *low_rank_tensors = ctx.saved_tensors
        bias = bias if ctx.has_bias else None
        needs_hidden, needs_weight, _, needs_bias = ctx.needs_input_grad[:4]
        needs_low_rank = ctx.needs_input_grad[12:]
        with _autocast_off(hidden.device):
            grad_hidden, grad_weight, grad_bias, grad_low_rank = _logprobs_backward(
                hidden,
                weight,
                targets,
                bias,
                log_z,
                grad_logprobs,
                ctx.temperature,
                ctx.logit_scale,
                ctx.softcap,
                (
                    needs_hidden,
                    needs_weight,
                    needs_bias,
                    [needs_low_rank[i : i + 3] for i in range(0, len(needs_low_rank), 3)],
                ),
                _low_rank_deltas(ctx.scalings, low_rank_tensors),
            )
        grad_low_rank_tensors = [
            None if grad is None else grad.to(tensor.dtype)
            for grad, tensor in zip((grad for grads in grad_low_rank for grad in grads), low_rank_tensors, strict=True)
        ]
        return (
            None if grad_hidden is None else grad_hidden.to(hidden.dtype),
            None if grad_weight is None else grad_weight.to(weight.dtype),
            None,
            None if grad_bias is None else grad_bias.to(bias.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *grad_low_rank_tensors,
        )


def chunked_head_logprobs_and_stats(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    temperature: float = 1.0,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    compute_entropy: bool = False,
    compute_mean_logits: bool = False,
    compute_is_top1: bool = False,
    compute_log_sum_sq_probs: bool = False,
    low_rank: Sequence[LowRankDelta] = (),
) -> ChunkedHeadStats:
    """Compute differentiable log-probs and optional detached metrics directly from hidden states without [N, V] logits."""
    _validate_low_rank(hidden, weight, low_rank)
    flat_hidden = hidden.reshape(-1, hidden.shape[-1])
    flat_targets = targets.reshape(-1)
    if flat_targets.numel() == 0:
        empty_f = torch.empty(targets.shape, device=hidden.device, dtype=torch.float32)
        empty_b = torch.empty(targets.shape, device=hidden.device, dtype=torch.bool)
        return ChunkedHeadStats(
            logprobs=empty_f,
            entropy=empty_f if compute_entropy else None,
            mean_logits=empty_f if compute_mean_logits else None,
            is_top1=empty_b if compute_is_top1 else None,
            log_sum_sq_probs=empty_f if compute_log_sum_sq_probs else None,
        )
    low_rank_tensors = [
        tensor
        for delta in low_rank
        for tensor in (delta.inputs.reshape(-1, delta.inputs.shape[-1]), delta.down, delta.up)
    ]
    logps, ent, mean_l, top1, sq = _HeadLogprobStatsFunction.apply(
        flat_hidden,
        weight,
        flat_targets,
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        compute_mean_logits,
        compute_is_top1,
        compute_log_sum_sq_probs,
        tuple(delta.scaling for delta in low_rank),
        *low_rank_tensors,
    )
    return ChunkedHeadStats(
        logprobs=logps.reshape(targets.shape),
        entropy=ent.reshape(targets.shape) if compute_entropy else None,
        mean_logits=mean_l.reshape(targets.shape) if compute_mean_logits else None,
        is_top1=top1.reshape(targets.shape) if compute_is_top1 else None,
        log_sum_sq_probs=sq.reshape(targets.shape) if compute_log_sum_sq_probs else None,
    )
