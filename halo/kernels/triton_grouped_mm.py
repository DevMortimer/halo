"""Sync-free persistent Triton grouped GEMM and post-router MoE fusion toggles for CUDA.

Replaces the host-syncing cuBLAS fallback of ``F.grouped_mm`` on SM < 90 while keeping SM 90+
CUTLASS grouped GEMM untouched by default, and provides fused dual-weight and residual-add
grouped GEMM kernels for MoE experts and native expert LoRA.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_flag, env_str, parse_flag

_sm_count_cache: dict[int, int] = {}
_auto_triton_gmm_cache: dict[int, bool] = {}


def moe_post_router_fusion_enabled() -> bool:
    """``HALO_MOE_POST_ROUTER_FUSION=0`` disables weighted-GLU commutation, bias fusion, and fast permute."""
    return env_flag("HALO_MOE_POST_ROUTER_FUSION", True)


def triton_grouped_mm_enabled(device: torch.device) -> bool:
    """Whether ``grouped_mm`` uses the sync-free Triton kernel on ``device`` (default ``auto``: SM < 90)."""
    if device.type != "cuda":
        return False
    raw = (env_str("HALO_MOE_TRITON_GROUPED_MM") or "auto").strip().lower()
    if raw == "auto":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        cached = _auto_triton_gmm_cache.get(idx)
        if cached is None:
            major, minor = torch.cuda.get_device_capability(idx)
            cached = (major * 10 + minor) < 90
            _auto_triton_gmm_cache[idx] = cached
        return cached
    parsed = parse_flag(raw)
    return bool(parsed) if parsed is not None else False


def _device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _sm_count_cache.get(idx)
    if count is None:
        count = torch.cuda.get_device_properties(idx).multi_processor_count
        _sm_count_cache[idx] = count
    return count


def _materialize_grad_output(grad_output: torch.Tensor) -> torch.Tensor:
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            return torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        return grad_output.contiguous()
    if grad_output.stride(-1) != 1:
        return grad_output.contiguous()
    return grad_output


def _select_fwd_tile(k: int, n: int) -> tuple[int, int, int, int, int, int]:
    """Return ``(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, sms_mult)``.

    Uses ``BLOCK_M=64`` for wide layers so non-uniform MoE expert routing avoids 128-row tail waste.
    """
    if n <= 32:
        return (64, 16, 64, 4, 3, 2)
    if n <= 64:
        return (64, 32, 64, 4, 3, 2)
    if k <= 32:
        return (64, 128, 16, 4, 3, 2)
    if k <= 64:
        return (64, 128, 32, 4, 3, 2)
    if k < 1024 and n >= 1408:
        return (64, 128, 32, 4, 3, 2)
    return (64, 128, 32, 4, 3, 2)


def _select_wgrad_tile(k: int, n: int) -> tuple[int, int, int, int, int]:
    """Return ``(BLOCK_M, BLOCK_K, BLOCK_N, num_warps, num_stages)``."""
    if n <= 32:
        return (64, 64, 16, 4, 3)
    if n <= 64:
        return (64, 64, 32, 4, 3)
    if k <= 32:
        return (64, 16, 128, 4, 3)
    if k <= 64:
        return (64, 32, 128, 4, 3)
    return (32, 64, 128, 4, 3)


@triton.jit
def _grouped_gemm_fwd_kernel(
    a_ptr,
    b_ptr,
    res_ptr,
    c_ptr,
    offs_ptr,
    K,
    N,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_rm,
    stride_rn,
    stride_cm,
    stride_cn,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    tidx = tl.program_id(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    last_tile = 0
    tile_idx = tidx

    for e in range(NUM_EXPERTS):
        start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end_m = tl.load(offs_ptr + e)
        m_size = end_m - start_m
        num_m_tiles = tl.cdiv(m_size, BLOCK_M)
        expert_tiles = num_m_tiles * num_n_tiles

        while tile_idx < last_tile + expert_tiles:
            local_idx = tile_idx - last_tile
            num_pid_in_group = GROUP_M * num_n_tiles
            group_id = local_idx // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (local_idx % group_size_m)
            pid_n = (local_idx % num_pid_in_group) // group_size_m

            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            m_mask = offs_m < m_size
            n_mask = offs_n < N

            a_ptrs = a_ptr + (start_m + offs_m[:, None]).to(tl.int64) * stride_am + offs_k[None, :].to(tl.int64) * stride_ak
            b_base = b_ptr + tl.cast(e, tl.int64) * stride_be
            b_ptrs = b_base + offs_k[:, None].to(tl.int64) * stride_bk + offs_n[None, :].to(tl.int64) * stride_bn

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            k_iters = tl.cdiv(K, BLOCK_K)
            for ki in range(k_iters):
                k_mask = offs_k < (K - ki * BLOCK_K)
                a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc = tl.dot(a, b, acc)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk

            c_mask = m_mask[:, None] & n_mask[None, :]
            if HAS_RESIDUAL:
                r_ptrs = res_ptr + (start_m + offs_m[:, None]).to(tl.int64) * stride_rm + offs_n[None, :].to(tl.int64) * stride_rn
                acc = acc + tl.load(r_ptrs, mask=c_mask, other=0.0).to(tl.float32)
            c_ptrs = c_ptr + (start_m + offs_m[:, None]).to(tl.int64) * stride_cm + offs_n[None, :].to(tl.int64) * stride_cn
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)

            tile_idx += NUM_PROGRAMS
        last_tile += expert_tiles


@triton.jit
def _grouped_gemm_wgrad_kernel(
    a_ptr,
    do_ptr,
    db_ptr,
    offs_ptr,
    K,
    N,
    stride_am,
    stride_ak,
    stride_dom,
    stride_don,
    stride_dbe,
    stride_dbk,
    stride_dbn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_K: tl.constexpr,
):
    pid = tl.program_id(0)
    e = tl.program_id(1)

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_K * num_n_tiles
    group_id = pid // num_pid_in_group
    first_pid_k = group_id * GROUP_K
    group_size_k = tl.minimum(num_k_tiles - first_pid_k, GROUP_K)
    pid_k = first_pid_k + (pid % group_size_k)
    pid_n = (pid % num_pid_in_group) // group_size_k

    start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
    end_m = tl.load(offs_ptr + e)
    m_size = end_m - start_m

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_mask = offs_k < K
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    if m_size > 0:
        offs_m = tl.arange(0, BLOCK_M)
        m_iters = tl.cdiv(m_size, BLOCK_M)
        a_ptrs = a_ptr + (start_m + offs_m[None, :]).to(tl.int64) * stride_am + offs_k[:, None].to(tl.int64) * stride_ak
        do_ptrs = do_ptr + (start_m + offs_m[:, None]).to(tl.int64) * stride_dom + offs_n[None, :].to(tl.int64) * stride_don
        for mi in range(m_iters):
            m_mask = offs_m < (m_size - mi * BLOCK_M)
            a_t = tl.load(a_ptrs, mask=k_mask[:, None] & m_mask[None, :], other=0.0)
            do = tl.load(do_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
            acc = tl.dot(a_t, do, acc)
            a_ptrs += BLOCK_M * stride_am
            do_ptrs += BLOCK_M * stride_dom

    db_ptrs = (
        db_ptr
        + tl.cast(e, tl.int64) * stride_dbe
        + offs_k[:, None].to(tl.int64) * stride_dbk
        + offs_n[None, :].to(tl.int64) * stride_dbn
    )
    tl.store(db_ptrs, acc.to(db_ptr.dtype.element_ty), mask=k_mask[:, None] & n_mask[None, :])


@triton.jit
def _dual_grouped_gemm_fwd_kernel(
    a_ptr,
    b1_ptr,
    b2_ptr,
    c_ptr,
    offs_ptr,
    K,
    N,
    stride_am,
    stride_ak,
    stride_b1e,
    stride_b1k,
    stride_b1n,
    stride_b2e,
    stride_b2k,
    stride_b2n,
    stride_cm,
    stride_cn,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Compute ``[A @ B1 | A @ B2]`` into contiguous ``[M_tot, 2*N]`` in one persistent launch."""
    tidx = tl.program_id(0)
    half_n_tiles = tl.cdiv(N, BLOCK_N)
    total_n_tiles = 2 * half_n_tiles
    last_tile = 0
    tile_idx = tidx

    for e in range(NUM_EXPERTS):
        start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end_m = tl.load(offs_ptr + e)
        m_size = end_m - start_m
        num_m_tiles = tl.cdiv(m_size, BLOCK_M)
        expert_tiles = num_m_tiles * total_n_tiles

        while tile_idx < last_tile + expert_tiles:
            local_idx = tile_idx - last_tile
            num_pid_in_group = GROUP_M * total_n_tiles
            group_id = local_idx // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (local_idx % group_size_m)
            pid_n_all = (local_idx % num_pid_in_group) // group_size_m

            is_second = pid_n_all >= half_n_tiles
            pid_n = tl.where(is_second, pid_n_all - half_n_tiles, pid_n_all)

            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            m_mask = offs_m < m_size
            n_mask = offs_n < N

            a_ptrs = a_ptr + (start_m + offs_m[:, None]).to(tl.int64) * stride_am + offs_k[None, :].to(tl.int64) * stride_ak
            if is_second:
                b_ptrs = (
                    b2_ptr
                    + tl.cast(e, tl.int64) * stride_b2e
                    + offs_k[:, None].to(tl.int64) * stride_b2k
                    + offs_n[None, :].to(tl.int64) * stride_b2n
                )
                step_bk = BLOCK_K * stride_b2k
                col_offset = N
            else:
                b_ptrs = (
                    b1_ptr
                    + tl.cast(e, tl.int64) * stride_b1e
                    + offs_k[:, None].to(tl.int64) * stride_b1k
                    + offs_n[None, :].to(tl.int64) * stride_b1n
                )
                step_bk = BLOCK_K * stride_b1k
                col_offset = 0

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            k_iters = tl.cdiv(K, BLOCK_K)
            for ki in range(k_iters):
                k_mask = offs_k < (K - ki * BLOCK_K)
                a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc = tl.dot(a, b, acc)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += step_bk

            c_ptrs = (
                c_ptr
                + (start_m + offs_m[:, None]).to(tl.int64) * stride_cm
                + (col_offset + offs_n[None, :]).to(tl.int64) * stride_cn
            )
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

            tile_idx += NUM_PROGRAMS
        last_tile += expert_tiles


@triton.jit
def _dual_grouped_gemm_dgrad_kernel(
    do_ptr,
    b1_ptr,
    b2_ptr,
    da_ptr,
    offs_ptr,
    N,
    K,
    stride_dom,
    stride_don,
    stride_b1e,
    stride_b1k,
    stride_b1n,
    stride_b2e,
    stride_b2k,
    stride_b2n,
    stride_dam,
    stride_dak,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Compute ``dA = dO[:, :N] @ B1^T + dO[:, N:] @ B2^T`` in one register accumulator."""
    tidx = tl.program_id(0)
    num_k_tiles = tl.cdiv(K, BLOCK_K)
    last_tile = 0
    tile_idx = tidx

    for e in range(NUM_EXPERTS):
        start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end_m = tl.load(offs_ptr + e)
        m_size = end_m - start_m
        num_m_tiles = tl.cdiv(m_size, BLOCK_M)
        expert_tiles = num_m_tiles * num_k_tiles

        while tile_idx < last_tile + expert_tiles:
            local_idx = tile_idx - last_tile
            num_pid_in_group = GROUP_M * num_k_tiles
            group_id = local_idx // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (local_idx % group_size_m)
            pid_k = (local_idx % num_pid_in_group) // group_size_m

            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
            offs_n = tl.arange(0, BLOCK_N)
            m_mask = offs_m < m_size
            k_mask = offs_k < K

            do1_ptrs = do_ptr + (start_m + offs_m[:, None]).to(tl.int64) * stride_dom + offs_n[None, :].to(tl.int64) * stride_don
            do2_ptrs = do1_ptrs + tl.cast(N, tl.int64) * stride_don
            b1_ptrs = (
                b1_ptr
                + tl.cast(e, tl.int64) * stride_b1e
                + offs_n[:, None].to(tl.int64) * stride_b1n
                + offs_k[None, :].to(tl.int64) * stride_b1k
            )
            b2_ptrs = (
                b2_ptr
                + tl.cast(e, tl.int64) * stride_b2e
                + offs_n[:, None].to(tl.int64) * stride_b2n
                + offs_k[None, :].to(tl.int64) * stride_b2k
            )

            acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
            n_iters = tl.cdiv(N, BLOCK_N)
            for ni in range(n_iters):
                n_mask = offs_n < (N - ni * BLOCK_N)
                do1 = tl.load(do1_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
                b1 = tl.load(b1_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                acc = tl.dot(do1, b1, acc)
                do1_ptrs += BLOCK_N * stride_don
                b1_ptrs += BLOCK_N * stride_b1n
            for ni in range(n_iters):
                n_mask = offs_n < (N - ni * BLOCK_N)
                do2 = tl.load(do2_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
                b2 = tl.load(b2_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                acc = tl.dot(do2, b2, acc)
                do2_ptrs += BLOCK_N * stride_don
                b2_ptrs += BLOCK_N * stride_b2n

            da_ptrs = da_ptr + (start_m + offs_m[:, None]).to(tl.int64) * stride_dam + offs_k[None, :].to(tl.int64) * stride_dak
            tl.store(da_ptrs, acc.to(da_ptr.dtype.element_ty), mask=m_mask[:, None] & k_mask[None, :])

            tile_idx += NUM_PROGRAMS
        last_tile += expert_tiles


def _launch_fwd(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
    m_tot, k = a.shape
    num_experts, _, n = b.shape
    if m_tot == 0:
        return torch.empty((0, n), device=a.device, dtype=a.dtype)
    if a.stride(-1) != 1:
        a = a.contiguous()
    if residual is not None and residual.stride(-1) != 1:
        residual = residual.contiguous()
    out = torch.empty((m_tot, n), device=a.device, dtype=a.dtype)
    bm, bn, bk, nw, ns, sms_mult = _select_fwd_tile(k, n)
    num_programs = _device_sm_count(a.device) * sms_mult
    res_arg = residual if residual is not None else out
    _grouped_gemm_fwd_kernel[(num_programs,)](
        a,
        b,
        res_arg,
        out,
        offs,
        k,
        n,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        res_arg.stride(0),
        res_arg.stride(1),
        out.stride(0),
        out.stride(1),
        NUM_EXPERTS=num_experts,
        NUM_PROGRAMS=num_programs,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        GROUP_M=4,
        HAS_RESIDUAL=residual is not None,
        num_warps=nw,
        num_stages=ns,
    )
    return out


def _launch_wgrad(a: torch.Tensor, do: torch.Tensor, offs: torch.Tensor, num_experts: int) -> torch.Tensor:
    m_tot, k = a.shape
    n = do.shape[1]
    if m_tot == 0:
        return torch.zeros((num_experts, k, n), device=a.device, dtype=a.dtype)
    if a.stride(-1) != 1:
        a = a.contiguous()
    do = _materialize_grad_output(do)
    db = torch.empty((num_experts, k, n), device=a.device, dtype=a.dtype)
    bm, bk, bn, nw, ns = _select_wgrad_tile(k, n)
    grid = (triton.cdiv(k, bk) * triton.cdiv(n, bn), num_experts)
    _grouped_gemm_wgrad_kernel[grid](
        a,
        do,
        db,
        offs,
        k,
        n,
        a.stride(0),
        a.stride(1),
        do.stride(0),
        do.stride(1),
        db.stride(0),
        db.stride(1),
        db.stride(2),
        BLOCK_M=bm,
        BLOCK_K=bk,
        BLOCK_N=bn,
        GROUP_K=4,
        num_warps=nw,
        num_stages=ns,
    )
    return db


class _TritonGroupedMMFunction(Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor):
        offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs_i32)
        return _launch_fwd(mat_a, mat_b, offs_i32)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_output = _materialize_grad_output(grad_output)
        grad_a = _launch_fwd(grad_output, mat_b.transpose(-2, -1), offs) if ctx.needs_input_grad[0] else None
        grad_b = _launch_wgrad(mat_a, grad_output, offs, mat_b.shape[0]) if ctx.needs_input_grad[1] else None
        return grad_a, grad_b, None


class _TritonGroupedMMAddFunction(Function):
    """Computes ``residual + mat_a @ mat_b`` with the add fused into the GEMM epilogue."""

    @staticmethod
    def forward(ctx, residual: torch.Tensor, mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor):
        offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs_i32)
        return _launch_fwd(mat_a, mat_b, offs_i32, residual=residual)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_output = _materialize_grad_output(grad_output)
        grad_res = grad_output if ctx.needs_input_grad[0] else None
        grad_a = _launch_fwd(grad_output, mat_b.transpose(-2, -1), offs) if ctx.needs_input_grad[1] else None
        grad_b = _launch_wgrad(mat_a, grad_output, offs, mat_b.shape[0]) if ctx.needs_input_grad[2] else None
        return grad_res, grad_a, grad_b, None


class _TritonDualGroupedMMFunction(Function):
    """Computes contiguous ``[mat_a @ mat_b1 | mat_a @ mat_b2]`` without concatenating the weights."""

    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, mat_b1: torch.Tensor, mat_b2: torch.Tensor, offs: torch.Tensor):
        offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b1, mat_b2, offs_i32)
        m_tot, k = mat_a.shape
        num_experts, _, n = mat_b1.shape
        if m_tot == 0:
            return torch.empty((0, 2 * n), device=mat_a.device, dtype=mat_a.dtype)
        a = mat_a if mat_a.stride(-1) == 1 else mat_a.contiguous()
        out = torch.empty((m_tot, 2 * n), device=a.device, dtype=a.dtype)
        bm, bn, bk, nw, ns, sms_mult = _select_fwd_tile(k, 2 * n)
        num_programs = _device_sm_count(a.device) * sms_mult
        _dual_grouped_gemm_fwd_kernel[(num_programs,)](
            a,
            mat_b1,
            mat_b2,
            out,
            offs_i32,
            k,
            n,
            a.stride(0),
            a.stride(1),
            mat_b1.stride(0),
            mat_b1.stride(1),
            mat_b1.stride(2),
            mat_b2.stride(0),
            mat_b2.stride(1),
            mat_b2.stride(2),
            out.stride(0),
            out.stride(1),
            NUM_EXPERTS=num_experts,
            NUM_PROGRAMS=num_programs,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=4,
            num_warps=nw,
            num_stages=ns,
        )
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b1, mat_b2, offs = ctx.saved_tensors
        grad_output = _materialize_grad_output(grad_output)
        m_tot, k = mat_a.shape
        num_experts, _, n = mat_b1.shape

        grad_a = None
        if ctx.needs_input_grad[0]:
            if m_tot == 0:
                grad_a = torch.empty((0, k), device=mat_a.device, dtype=mat_a.dtype)
            else:
                grad_a = torch.empty((m_tot, k), device=mat_a.device, dtype=mat_a.dtype)
                bm, bk, bn, nw, ns, sms_mult = _select_fwd_tile(2 * n, k)
                num_programs = _device_sm_count(mat_a.device) * sms_mult
                _dual_grouped_gemm_dgrad_kernel[(num_programs,)](
                    grad_output,
                    mat_b1,
                    mat_b2,
                    grad_a,
                    offs,
                    n,
                    k,
                    grad_output.stride(0),
                    grad_output.stride(1),
                    mat_b1.stride(0),
                    mat_b1.stride(1),
                    mat_b1.stride(2),
                    mat_b2.stride(0),
                    mat_b2.stride(1),
                    mat_b2.stride(2),
                    grad_a.stride(0),
                    grad_a.stride(1),
                    NUM_EXPERTS=num_experts,
                    NUM_PROGRAMS=num_programs,
                    BLOCK_M=bm,
                    BLOCK_K=bk,
                    BLOCK_N=bn,
                    GROUP_M=4,
                    num_warps=nw,
                    num_stages=ns,
                )

        grad_b1 = _launch_wgrad(mat_a, grad_output[:, :n], offs, num_experts) if ctx.needs_input_grad[1] else None
        grad_b2 = _launch_wgrad(mat_a, grad_output[:, n:], offs, num_experts) if ctx.needs_input_grad[2] else None
        return grad_a, grad_b1, grad_b2, None


def triton_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, *, offs: torch.Tensor) -> torch.Tensor:
    return _TritonGroupedMMFunction.apply(mat_a, mat_b, offs)


def triton_grouped_mm_add(
    residual: torch.Tensor, mat_a: torch.Tensor, mat_b: torch.Tensor, *, offs: torch.Tensor
) -> torch.Tensor:
    return _TritonGroupedMMAddFunction.apply(residual, mat_a, mat_b, offs)


def triton_dual_grouped_mm(
    mat_a: torch.Tensor, mat_b1: torch.Tensor, mat_b2: torch.Tensor, *, offs: torch.Tensor
) -> torch.Tensor:
    return _TritonDualGroupedMMFunction.apply(mat_a, mat_b1, mat_b2, offs)
