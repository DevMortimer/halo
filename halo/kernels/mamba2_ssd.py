"""Fused Triton Mamba-2 State Space Duality (SSD) forward and backward kernels for Nemotron-H.

Replaces eager fp32 ``torch.einsum`` with tiled tensor-core ``tl.dot``, O(nchunks) state passing,
and native ``seq_idx`` document masking (disable via ``HALO_MAMBA2_TRITON=0``)."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import mamba2_triton_enabled as _env_mamba2_triton_enabled


def mamba2_triton_enabled() -> bool:
    return _env_mamba2_triton_enabled()


def _triton_dot_dtype(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float16:
        return tl.float16
    return tl.float32


@functools.lru_cache(maxsize=64)
def _ssd_launch_cfg(device_index: int, kind: str, is_low_prec: bool, full_tile: bool = True) -> tuple[int, int]:
    """Capability-aware (num_warps, num_stages) keeping Ampere SRAM-safe while pipelining Hopper and Blackwell."""
    major, _minor = torch.cuda.get_device_capability(device_index)
    if kind == "state_pass":
        return (2, 3) if major >= 9 else (1, 2)
    if kind == "cumsum":
        return (4, 2)
    if major >= 10:
        # Blackwell sm_100+: 3-stage bf16/fp16 pipeline with 4 warps avoids TMEM oversubscription.
        return (4, 3) if is_low_prec else (4, 2)
    if major == 9:
        # Hopper sm_90: 228 KB SMEM supports 4-stage simple dots and 8-warp/3-stage multi-accum bwd tiles.
        if not is_low_prec:
            return (4, 3) if kind == "dot_simple" else (4, 2)
        if kind == "dot_simple":
            return (4, 4)
        if kind == "dot_heavy":
            return (8 if full_tile else 4, 3)
        return (4, 3)
    # Ampere sm_80/sm_86 and older: verified SRAM-safe defaults.
    return (4, 2)


@triton.jit
def _ssd_chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    dA_cumsum_ptr,
    seqlen,
    chunk_size,
    nheads,
    dt_min,
    dt_max,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_out_b,
    stride_out_h,
    stride_out_c,
    stride_out_q,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_h = tl.program_id(2).to(tl.int64)

    q = tl.arange(0, BLOCK_Q)
    q64 = q.to(tl.int64)
    pos = pid_c * chunk_size + q64
    mask = (q < chunk_size) & (pos < seqlen)

    dt = tl.load(dt_ptr + pid_b * stride_dt_b + pos * stride_dt_l + pid_h * stride_dt_h, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_DT_BIAS:
        dt = dt + tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    if DT_SOFTPLUS:
        dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(dt, 20.0))), dt)
    dt = tl.minimum(tl.maximum(dt, dt_min), dt_max)
    dt = tl.where(mask, dt, 0.0)

    a_val = tl.load(A_ptr + pid_h).to(tl.float32)
    dA = dt * a_val
    dA_cs = tl.cumsum(dA, axis=0)

    out_base = pid_b * stride_out_b + pid_h * stride_out_h + pid_c * stride_out_c
    q_mask = q < chunk_size
    tl.store(dt_out_ptr + out_base + q64 * stride_out_q, dt, mask=q_mask)
    tl.store(dA_cumsum_ptr + out_base + q64 * stride_out_q, dA_cs, mask=q_mask)


@triton.jit
def _ssd_chunk_state_fwd_kernel(
    x_ptr,
    b_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    seqlen,
    chunk_size,
    headdim,
    dstate,
    nheads_ngroups_ratio,
    n_p_tiles,
    n_n_tiles,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_seq_b,
    stride_seq_l,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hpn = tl.program_id(2)
    pid_n_tile = pid_hpn % n_n_tiles
    tmp = pid_hpn // n_n_tiles
    pid_p_tile = tmp % n_p_tiles
    pid_h = (tmp // n_p_tiles).to(tl.int64)
    pid_g = pid_h // nheads_ngroups_ratio

    p = (pid_p_tile * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
    n = (pid_n_tile * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    p_valid = p < headdim
    n_valid = n < dstate

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    last_q = tl.minimum(chunk_size, seqlen - pid_c * chunk_size) - 1
    dA_last = tl.load(dA_cs_ptr + dt_base + last_q * stride_dt_q)
    if HAS_SEQ_IDX:
        seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * chunk_size + last_q) * stride_seq_l)

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for q0 in range(0, chunk_size, BLOCK_Q):
        q = (q0 + tl.arange(0, BLOCK_Q)).to(tl.int64)
        pos = pid_c * chunk_size + q
        q_valid = (q < chunk_size) & (pos < seqlen)

        dt = tl.load(dt_ptr + dt_base + q * stride_dt_q, mask=q_valid, other=0.0)
        dA_cs = tl.load(dA_cs_ptr + dt_base + q * stride_dt_q, mask=q_valid, other=0.0)
        scale = tl.exp(tl.minimum(dA_last - dA_cs, 0.0)) * dt
        if HAS_SEQ_IDX:
            seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + pos * stride_seq_l, mask=q_valid, other=-1)
            scale = tl.where(seq_q == seq_last, scale, 0.0)
        scale = tl.where(q_valid, scale, 0.0)

        x = tl.load(
            x_ptr + pid_b * stride_x_b + pos[:, None] * stride_x_l + pid_h * stride_x_h + p[None, :] * stride_x_p,
            mask=q_valid[:, None] & p_valid[None, :],
            other=0.0,
        ).to(tl.float32)
        b = tl.load(
            b_ptr + pid_b * stride_b_b + pos[:, None] * stride_b_l + pid_g * stride_b_g + n[None, :] * stride_b_n,
            mask=q_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)

        x_scaled = (x * scale[:, None]).to(DOT_DTYPE)
        acc = tl.dot(tl.trans(x_scaled), b, acc, out_dtype=tl.float32)

    st_ptrs = (
        states_ptr
        + pid_b * stride_st_b
        + pid_c * stride_st_c
        + pid_h * stride_st_h
        + p[:, None] * stride_st_p
        + n[None, :] * stride_st_n
    )
    tl.store(st_ptrs, acc, mask=p_valid[:, None] & n_valid[None, :])


@triton.jit
def _ssd_state_passing_fwd_kernel(
    states_ptr,
    dA_cs_ptr,
    init_ptr,
    seq_idx_ptr,
    out_ptr,
    final_ptr,
    nchunks,
    seqlen,
    chunk_size,
    dim_pn,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_d,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_q,
    stride_init_b,
    stride_init_h,
    stride_init_d,
    stride_seq_b,
    stride_seq_l,
    HAS_INIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < dim_pn

    if HAS_INIT:
        state = tl.load(
            init_ptr + pid_b * stride_init_b + pid_h * stride_init_h + offs * stride_init_d, mask=mask, other=0.0
        ).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_D,), dtype=tl.float32)

    st_base = pid_b * stride_st_b + pid_h * stride_st_h
    da_base = pid_b * stride_da_b + pid_h * stride_da_h

    for c in range(nchunks):
        c64 = tl.zeros((), dtype=tl.int64) + c
        st_off = st_base + c64 * stride_st_c + offs * stride_st_d
        # Read chunk's own state before writing prev_state so out_ptr may alias states_ptr in-place.
        new_st = tl.load(states_ptr + st_off, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + st_off, state, mask=mask)
        last_q = tl.minimum(chunk_size, seqlen - c64 * chunk_size) - 1
        dA_last = tl.load(dA_cs_ptr + da_base + c64 * stride_da_c + last_q * stride_da_q)
        decay = tl.exp(dA_last)
        if HAS_SEQ_IDX:
            seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c64 * chunk_size) * stride_seq_l)
            seq_end = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c64 * chunk_size + last_q) * stride_seq_l)
            prev_pos = tl.maximum(c64 * chunk_size - 1, 0)
            seq_prev = tl.load(seq_idx_ptr + pid_b * stride_seq_b + prev_pos * stride_seq_l, mask=c > 0, other=-1)
            same = (seq_start == seq_end) & ((c == 0) | (seq_start == seq_prev))
            decay = tl.where(same, decay, 0.0)
        state = state * decay + new_st

    tl.store(final_ptr + pid_b * stride_init_b + pid_h * stride_init_h + offs * stride_init_d, state, mask=mask)


@triton.jit
def _ssd_bmm_cb_fwd_kernel(
    c_ptr,
    b_ptr,
    cb_ptr,
    seqlen,
    chunk_size,
    dstate,
    n_m_tiles,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    DOT_DTYPE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_cmk = tl.program_id(1)
    pid_k = pid_cmk % n_m_tiles
    tmp = pid_cmk // n_m_tiles
    pid_m = tmp % n_m_tiles
    pid_c = (tmp // n_m_tiles).to(tl.int64)
    pid_g = tl.program_id(2).to(tl.int64)

    if pid_m < pid_k:
        return
    if pid_c * chunk_size + pid_m * BLOCK_Q >= seqlen:
        return

    m_offs = (pid_m * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    k_offs = (pid_k * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    m_pos = pid_c * chunk_size + m_offs
    k_pos = pid_c * chunk_size + k_offs
    m_valid = (m_offs < chunk_size) & (m_pos < seqlen)
    k_valid = (k_offs < chunk_size) & (k_pos < seqlen)

    cb = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)
    for n0 in range(0, dstate, BLOCK_N):
        n_offs = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_valid = n_offs < dstate
        c_tile = tl.load(
            c_ptr
            + pid_b * stride_c_b
            + m_pos[:, None] * stride_c_l
            + pid_g * stride_c_g
            + n_offs[None, :] * stride_c_n,
            mask=m_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        b_tile = tl.load(
            b_ptr
            + pid_b * stride_b_b
            + k_pos[:, None] * stride_b_l
            + pid_g * stride_b_g
            + n_offs[None, :] * stride_b_n,
            mask=k_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        cb = tl.dot(c_tile, tl.trans(b_tile), cb, out_dtype=tl.float32)

    causal = (m_offs[:, None] >= k_offs[None, :]) & m_valid[:, None] & k_valid[None, :]
    cb = tl.where(causal, cb, 0.0)
    cb_ptrs = (
        cb_ptr
        + pid_b * stride_cb_b
        + pid_c * stride_cb_c
        + pid_g * stride_cb_g
        + m_offs[:, None] * stride_cb_m
        + k_offs[None, :] * stride_cb_k
    )
    tl.store(cb_ptrs, cb, mask=(m_offs < chunk_size)[:, None] & (k_offs < chunk_size)[None, :])


@triton.jit
def _ssd_chunk_scan_fwd_kernel(
    x_ptr,
    cb_ptr,
    c_ptr,
    dt_ptr,
    dA_cs_ptr,
    prev_states_ptr,
    D_ptr,
    seq_idx_ptr,
    out_ptr,
    seqlen,
    chunk_size,
    headdim,
    dstate,
    nheads_ngroups_ratio,
    n_m_tiles,
    n_p_tiles,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_cm = tl.program_id(1)
    pid_c = (pid_cm // n_m_tiles).to(tl.int64)
    pid_m = pid_cm % n_m_tiles
    pid_hp = tl.program_id(2)
    pid_h = (pid_hp // n_p_tiles).to(tl.int64)
    pid_p = (pid_hp % n_p_tiles).to(tl.int64)
    pid_g = pid_h // nheads_ngroups_ratio

    if pid_c * chunk_size + pid_m * BLOCK_M >= seqlen:
        return

    m_offs = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    p_offs = (pid_p * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
    m_pos = pid_c * chunk_size + m_offs
    m_valid = (m_offs < chunk_size) & (m_pos < seqlen)
    p_valid = p_offs < headdim

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    dA_m = tl.load(dA_cs_ptr + dt_base + m_offs * stride_dt_q, mask=m_valid, other=0.0)
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + m_pos * stride_seq_l, mask=m_valid, other=-1)

    y_off = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
    for n0 in range(0, dstate, BLOCK_N):
        n_offs = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_valid = n_offs < dstate
        c_tile = tl.load(
            c_ptr
            + pid_b * stride_c_b
            + m_pos[:, None] * stride_c_l
            + pid_g * stride_c_g
            + n_offs[None, :] * stride_c_n,
            mask=m_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        st_tile = tl.load(
            prev_states_ptr
            + pid_b * stride_st_b
            + pid_c * stride_st_c
            + pid_h * stride_st_h
            + p_offs[:, None] * stride_st_p
            + n_offs[None, :] * stride_st_n,
            mask=p_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        y_off = tl.dot(c_tile, tl.trans(st_tile), y_off, out_dtype=tl.float32)

    off_scale = tl.exp(dA_m)
    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * chunk_size) * stride_seq_l)
        prev_pos = tl.maximum(pid_c * chunk_size - 1, 0)
        seq_prev = tl.load(seq_idx_ptr + pid_b * stride_seq_b + prev_pos * stride_seq_l, mask=pid_c > 0, other=-1)
        off_ok = (seq_m == seq_start) & ((pid_c == 0) | (seq_start == seq_prev))
        off_scale = tl.where(off_ok, off_scale, 0.0)
    y = y_off * off_scale[:, None]

    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    k_limit = (pid_m + 1) * BLOCK_M
    for k0 in range(0, k_limit, BLOCK_K):
        k_offs = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        k_pos = pid_c * chunk_size + k_offs
        k_valid = (k_offs < chunk_size) & (k_pos < seqlen)

        cb = tl.load(
            cb_ptr + cb_base + m_offs[:, None] * stride_cb_m + k_offs[None, :] * stride_cb_k,
            mask=m_valid[:, None] & k_valid[None, :],
            other=0.0,
        ).to(tl.float32)

        dA_k = tl.load(dA_cs_ptr + dt_base + k_offs * stride_dt_q, mask=k_valid, other=0.0)
        causal = (m_offs[:, None] >= k_offs[None, :]) & m_valid[:, None] & k_valid[None, :]
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + k_pos * stride_seq_l, mask=k_valid, other=-2)
            causal = causal & (seq_m[:, None] == seq_k[None, :])
        decay_diff = tl.where(causal, dA_m[:, None] - dA_k[None, :], -1e9)
        M = tl.where(causal, cb * tl.exp(decay_diff), 0.0).to(DOT_DTYPE)

        dt_k = tl.load(dt_ptr + dt_base + k_offs * stride_dt_q, mask=k_valid, other=0.0)
        x_k = tl.load(
            x_ptr
            + pid_b * stride_x_b
            + k_pos[:, None] * stride_x_l
            + pid_h * stride_x_h
            + p_offs[None, :] * stride_x_p,
            mask=k_valid[:, None] & p_valid[None, :],
            other=0.0,
        ).to(tl.float32)
        x_dt = (x_k * dt_k[:, None]).to(DOT_DTYPE)
        y = tl.dot(M, x_dt, y, out_dtype=tl.float32)

    if HAS_D:
        x_m = tl.load(
            x_ptr
            + pid_b * stride_x_b
            + m_pos[:, None] * stride_x_l
            + pid_h * stride_x_h
            + p_offs[None, :] * stride_x_p,
            mask=m_valid[:, None] & p_valid[None, :],
            other=0.0,
        ).to(tl.float32)
        d_val = tl.load(D_ptr + pid_h).to(tl.float32)
        y = y + x_m * d_val

    tl.store(
        out_ptr + pid_b * stride_o_b + m_pos[:, None] * stride_o_l + pid_h * stride_o_h + p_offs[None, :] * stride_o_p,
        y,
        mask=m_valid[:, None] & p_valid[None, :],
    )


@triton.jit
def _ssd_chunk_scan_bwd_dstates_kernel(
    dout_ptr,
    c_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dstates_ptr,
    seqlen,
    chunk_size,
    headdim,
    dstate,
    nheads_ngroups_ratio,
    n_p_tiles,
    n_n_tiles,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_q,
    stride_seq_b,
    stride_seq_l,
    stride_ds_b,
    stride_ds_c,
    stride_ds_h,
    stride_ds_p,
    stride_ds_n,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hpn = tl.program_id(2)
    pid_n_tile = pid_hpn % n_n_tiles
    tmp = pid_hpn // n_n_tiles
    pid_p_tile = tmp % n_p_tiles
    pid_h = (tmp // n_p_tiles).to(tl.int64)
    pid_g = pid_h // nheads_ngroups_ratio

    p = (pid_p_tile * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
    n = (pid_n_tile * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    p_valid = p < headdim
    n_valid = n < dstate

    ds_ptrs = (
        dstates_ptr
        + pid_b * stride_ds_b
        + pid_c * stride_ds_c
        + pid_h * stride_ds_h
        + p[:, None] * stride_ds_p
        + n[None, :] * stride_ds_n
    )

    da_base = pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c
    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * chunk_size) * stride_seq_l)
        prev_pos = tl.maximum(pid_c * chunk_size - 1, 0)
        seq_prev = tl.load(seq_idx_ptr + pid_b * stride_seq_b + prev_pos * stride_seq_l, mask=pid_c > 0, other=-1)
        carry = (pid_c == 0) | (seq_start == seq_prev)

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for q0 in range(0, chunk_size, BLOCK_Q):
        q = (q0 + tl.arange(0, BLOCK_Q)).to(tl.int64)
        pos = pid_c * chunk_size + q
        q_valid = (q < chunk_size) & (pos < seqlen)

        dA_q = tl.load(dA_cs_ptr + da_base + q * stride_da_q, mask=q_valid, other=0.0)
        off_scale = tl.exp(dA_q)
        if HAS_SEQ_IDX:
            seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + pos * stride_seq_l, mask=q_valid, other=-1)
            off_scale = tl.where((seq_q == seq_start) & carry, off_scale, 0.0)
        off_scale = tl.where(q_valid, off_scale, 0.0)

        do_tile = tl.load(
            dout_ptr
            + pid_b * stride_do_b
            + pos[:, None] * stride_do_l
            + pid_h * stride_do_h
            + p[None, :] * stride_do_p,
            mask=q_valid[:, None] & p_valid[None, :],
            other=0.0,
        ).to(tl.float32)
        c_tile = tl.load(
            c_ptr + pid_b * stride_c_b + pos[:, None] * stride_c_l + pid_g * stride_c_g + n[None, :] * stride_c_n,
            mask=q_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)

        do_scaled = (do_tile * off_scale[:, None]).to(DOT_DTYPE)
        acc = tl.dot(tl.trans(do_scaled), c_tile, acc, out_dtype=tl.float32)

    tl.store(ds_ptrs, acc, mask=p_valid[:, None] & n_valid[None, :])


@triton.jit
def _ssd_state_passing_bwd_kernel(
    dstates_ptr,
    prev_states_ptr,
    dA_cs_ptr,
    dfinal_ptr,
    seq_idx_ptr,
    dinit_ptr,
    ddA_cs_ptr,
    nchunks,
    seqlen,
    chunk_size,
    dim_pn,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_d,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_q,
    stride_init_b,
    stride_init_h,
    stride_init_d,
    stride_seq_b,
    stride_seq_l,
    HAS_DFINAL: tl.constexpr,
    HAS_DINIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < dim_pn

    if HAS_DFINAL:
        running = tl.load(
            dfinal_ptr + pid_b * stride_init_b + pid_h * stride_init_h + offs * stride_init_d, mask=mask, other=0.0
        ).to(tl.float32)
    else:
        running = tl.zeros((BLOCK_D,), dtype=tl.float32)

    st_base = pid_b * stride_st_b + pid_h * stride_st_h
    da_base = pid_b * stride_da_b + pid_h * stride_da_h

    for i in range(nchunks):
        c = nchunks - 1 - i
        c64 = tl.zeros((), dtype=tl.int64) + c
        st_off = st_base + c64 * stride_st_c + offs * stride_st_d
        # Read dprev_local before overwriting dstates[c] in-place with dnew_states[c].
        dprev_c = tl.load(dstates_ptr + st_off, mask=mask, other=0.0).to(tl.float32)
        prev_c = tl.load(prev_states_ptr + st_off, mask=mask, other=0.0).to(tl.float32)
        tl.store(dstates_ptr + st_off, running, mask=mask)

        last_q = tl.minimum(chunk_size, seqlen - c64 * chunk_size) - 1
        dA_last = tl.load(dA_cs_ptr + da_base + c64 * stride_da_c + last_q * stride_da_q)
        decay = tl.exp(dA_last)
        if HAS_SEQ_IDX:
            seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c64 * chunk_size) * stride_seq_l)
            seq_end = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c64 * chunk_size + last_q) * stride_seq_l)
            prev_pos = tl.maximum(c64 * chunk_size - 1, 0)
            seq_prev = tl.load(seq_idx_ptr + pid_b * stride_seq_b + prev_pos * stride_seq_l, mask=c > 0, other=-1)
            same = (seq_start == seq_end) & ((c == 0) | (seq_start == seq_prev))
            decay = tl.where(same, decay, 0.0)

        ddA_pass_part = tl.sum(tl.where(mask, running * prev_c, 0.0), axis=0) * decay
        tl.atomic_add(ddA_cs_ptr + da_base + c64 * stride_da_c + last_q * stride_da_q, ddA_pass_part)
        running = dprev_c + running * decay

    if HAS_DINIT:
        tl.store(dinit_ptr + pid_b * stride_init_b + pid_h * stride_init_h + offs * stride_init_d, running, mask=mask)


@triton.jit
def _ssd_bmm_cb_bwd_kernel(
    x_ptr,
    dout_ptr,
    b_ptr,
    c_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    cb_ptr,
    dcb_ptr,
    ddA_cs_ptr,
    seqlen,
    chunk_size,
    headdim,
    dstate,
    nheads_ngroups_ratio,
    n_m_tiles,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_seq_b,
    stride_seq_l,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_cmk = tl.program_id(1)
    pid_k = pid_cmk % n_m_tiles
    tmp = pid_cmk // n_m_tiles
    pid_m = tmp % n_m_tiles
    pid_c = (tmp // n_m_tiles).to(tl.int64)
    pid_g = tl.program_id(2).to(tl.int64)

    if pid_m < pid_k:
        return
    if pid_c * chunk_size + pid_m * BLOCK_Q >= seqlen:
        return

    m_offs = (pid_m * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    k_offs = (pid_k * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    m_pos = pid_c * chunk_size + m_offs
    k_pos = pid_c * chunk_size + k_offs
    m_valid = (m_offs < chunk_size) & (m_pos < seqlen)
    k_valid = (k_offs < chunk_size) & (k_pos < seqlen)

    cb = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)
    for n0 in range(0, dstate, BLOCK_N):
        n_offs = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_valid = n_offs < dstate
        c_tile = tl.load(
            c_ptr
            + pid_b * stride_c_b
            + m_pos[:, None] * stride_c_l
            + pid_g * stride_c_g
            + n_offs[None, :] * stride_c_n,
            mask=m_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        b_tile = tl.load(
            b_ptr
            + pid_b * stride_b_b
            + k_pos[:, None] * stride_b_l
            + pid_g * stride_b_g
            + n_offs[None, :] * stride_b_n,
            mask=k_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        cb = tl.dot(c_tile, tl.trans(b_tile), cb, out_dtype=tl.float32)

    causal = (m_offs[:, None] >= k_offs[None, :]) & m_valid[:, None] & k_valid[None, :]
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + m_pos * stride_seq_l, mask=m_valid, other=-1)
        seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + k_pos * stride_seq_l, mask=k_valid, other=-2)
        causal = causal & (seq_m[:, None] == seq_k[None, :])

    cb_store = tl.where(causal, cb, 0.0)
    cb_off = (
        pid_b * stride_cb_b
        + pid_c * stride_cb_c
        + pid_g * stride_cb_g
        + m_offs[:, None] * stride_cb_m
        + k_offs[None, :] * stride_cb_k
    )
    q_store_mask = (m_offs < chunk_size)[:, None] & (k_offs < chunk_size)[None, :]
    tl.store(cb_ptr + cb_off, cb_store, mask=q_store_mask)

    dcb_acc = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)
    is_diag = pid_m == pid_k
    for r in range(nheads_ngroups_ratio):
        h = pid_g * nheads_ngroups_ratio + r
        dt_base = pid_b * stride_dt_b + h * stride_dt_h + pid_c * stride_dt_c

        dm_raw = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)
        for p0 in range(0, headdim, BLOCK_P):
            p_offs = (p0 + tl.arange(0, BLOCK_P)).to(tl.int64)
            p_valid = p_offs < headdim
            do_tile = tl.load(
                dout_ptr
                + pid_b * stride_do_b
                + m_pos[:, None] * stride_do_l
                + h * stride_do_h
                + p_offs[None, :] * stride_do_p,
                mask=m_valid[:, None] & p_valid[None, :],
                other=0.0,
            ).to(DOT_DTYPE)
            x_tile = tl.load(
                x_ptr
                + pid_b * stride_x_b
                + k_pos[:, None] * stride_x_l
                + h * stride_x_h
                + p_offs[None, :] * stride_x_p,
                mask=k_valid[:, None] & p_valid[None, :],
                other=0.0,
            ).to(DOT_DTYPE)
            dm_raw = tl.dot(do_tile, tl.trans(x_tile), dm_raw, out_dtype=tl.float32)

        dt_k = tl.load(dt_ptr + dt_base + k_offs * stride_dt_q, mask=k_valid, other=0.0)
        dA_m = tl.load(dA_cs_ptr + dt_base + m_offs * stride_dt_q, mask=m_valid, other=0.0)
        dA_k = tl.load(dA_cs_ptr + dt_base + k_offs * stride_dt_q, mask=k_valid, other=0.0)
        decay_diff = tl.where(causal, dA_m[:, None] - dA_k[None, :], -1e9)
        L = tl.where(causal, tl.exp(decay_diff), 0.0)

        dm_l = dm_raw * (dt_k[None, :] * L)
        dcb_acc = dcb_acc + dm_l
        dL = dm_l * cb_store
        ddA_row = tl.sum(dL, axis=1)
        ddA_col = -tl.sum(dL, axis=0)
        if is_diag:
            tl.atomic_add(ddA_cs_ptr + dt_base + m_offs * stride_dt_q, ddA_row + ddA_col, mask=m_valid)
        else:
            tl.atomic_add(ddA_cs_ptr + dt_base + m_offs * stride_dt_q, ddA_row, mask=m_valid)
            tl.atomic_add(ddA_cs_ptr + dt_base + k_offs * stride_dt_q, ddA_col, mask=k_valid)

    tl.store(dcb_ptr + cb_off, dcb_acc, mask=q_store_mask)


@triton.jit
def _ssd_chunk_scan_bwd_dx_kernel(
    x_ptr,
    dout_ptr,
    b_ptr,
    cb_ptr,
    dt_ptr,
    dA_cs_ptr,
    dnew_states_ptr,
    D_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_out_ptr,
    ddA_cs_ptr,
    dD_ptr,
    seqlen,
    chunk_size,
    headdim,
    dstate,
    nheads_ngroups_ratio,
    n_k_tiles,
    n_p_tiles,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_dx_b,
    stride_dx_l,
    stride_dx_h,
    stride_dx_p,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    SINGLE_P_TILE: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_ck = tl.program_id(1)
    pid_c = (pid_ck // n_k_tiles).to(tl.int64)
    pid_k = pid_ck % n_k_tiles
    pid_hp = tl.program_id(2)
    pid_h = (pid_hp // n_p_tiles).to(tl.int64)
    pid_p = (pid_hp % n_p_tiles).to(tl.int64)
    pid_g = pid_h // nheads_ngroups_ratio

    if pid_c * chunk_size + pid_k * BLOCK_Q >= seqlen:
        return

    k_offs = (pid_k * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    p_offs = (pid_p * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
    k_pos = pid_c * chunk_size + k_offs
    k_valid = (k_offs < chunk_size) & (k_pos < seqlen)
    p_valid = p_offs < headdim

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    dt_k = tl.load(dt_ptr + dt_base + k_offs * stride_dt_q, mask=k_valid, other=0.0)
    dA_k = tl.load(dA_cs_ptr + dt_base + k_offs * stride_dt_q, mask=k_valid, other=0.0)
    if HAS_SEQ_IDX:
        seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + k_pos * stride_seq_l, mask=k_valid, other=-1)
    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    dxdt_diag = tl.zeros((BLOCK_Q, BLOCK_P), dtype=tl.float32)
    for m0 in range(pid_k * BLOCK_Q, chunk_size, BLOCK_Q):
        m_offs = (m0 + tl.arange(0, BLOCK_Q)).to(tl.int64)
        m_pos = pid_c * chunk_size + m_offs
        m_valid = (m_offs < chunk_size) & (m_pos < seqlen)

        cb_mk = tl.load(
            cb_ptr + cb_base + m_offs[:, None] * stride_cb_m + k_offs[None, :] * stride_cb_k,
            mask=m_valid[:, None] & k_valid[None, :],
            other=0.0,
        ).to(tl.float32)
        dA_m = tl.load(dA_cs_ptr + dt_base + m_offs * stride_dt_q, mask=m_valid, other=0.0)
        causal = (m_offs[:, None] >= k_offs[None, :]) & m_valid[:, None] & k_valid[None, :]
        if HAS_SEQ_IDX:
            seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + m_pos * stride_seq_l, mask=m_valid, other=-2)
            causal = causal & (seq_m[:, None] == seq_k[None, :])
        decay_diff = tl.where(causal, dA_m[:, None] - dA_k[None, :], -1e9)
        M = tl.where(causal, cb_mk * tl.exp(decay_diff), 0.0).to(DOT_DTYPE)

        do_m = tl.load(
            dout_ptr
            + pid_b * stride_do_b
            + m_pos[:, None] * stride_do_l
            + pid_h * stride_do_h
            + p_offs[None, :] * stride_do_p,
            mask=m_valid[:, None] & p_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        dxdt_diag = tl.dot(tl.trans(M), do_m, dxdt_diag, out_dtype=tl.float32)

    kp_mask = k_valid[:, None] & p_valid[None, :]
    x_k = tl.load(
        x_ptr + pid_b * stride_x_b + k_pos[:, None] * stride_x_l + pid_h * stride_x_h + p_offs[None, :] * stride_x_p,
        mask=kp_mask,
        other=0.0,
    ).to(tl.float32)
    ddt_diag_k = tl.sum(tl.where(kp_mask, dxdt_diag * x_k, 0.0), axis=1)
    dx_tot = dxdt_diag * dt_k[:, None]

    if HAS_D:
        do_k = tl.load(
            dout_ptr
            + pid_b * stride_do_b
            + k_pos[:, None] * stride_do_l
            + pid_h * stride_do_h
            + p_offs[None, :] * stride_do_p,
            mask=kp_mask,
            other=0.0,
        ).to(tl.float32)
        d_val = tl.load(D_ptr + pid_h).to(tl.float32)
        dx_tot = dx_tot + do_k * d_val
        dD_part = tl.sum(tl.where(kp_mask, do_k * x_k, 0.0))
        tl.atomic_add(dD_ptr + pid_h, dD_part)

    dx_st_raw = tl.zeros((BLOCK_Q, BLOCK_P), dtype=tl.float32)
    for n0 in range(0, dstate, BLOCK_N):
        n_offs = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_valid = n_offs < dstate
        b_kn = tl.load(
            b_ptr
            + pid_b * stride_b_b
            + k_pos[:, None] * stride_b_l
            + pid_g * stride_b_g
            + n_offs[None, :] * stride_b_n,
            mask=k_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        dst_pn = tl.load(
            dnew_states_ptr
            + pid_b * stride_st_b
            + pid_c * stride_st_c
            + pid_h * stride_st_h
            + p_offs[:, None] * stride_st_p
            + n_offs[None, :] * stride_st_n,
            mask=p_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        dx_st_raw = tl.dot(b_kn, tl.trans(dst_pn), dx_st_raw, out_dtype=tl.float32)

    last_q = tl.minimum(chunk_size, seqlen - pid_c * chunk_size) - 1
    dA_last = tl.load(dA_cs_ptr + dt_base + last_q * stride_dt_q)
    s_scale = tl.exp(tl.minimum(dA_last - dA_k, 0.0))
    if HAS_SEQ_IDX:
        seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * chunk_size + last_q) * stride_seq_l)
        s_scale = tl.where(seq_k == seq_last, s_scale, 0.0)
    s_scale = tl.where(k_valid, s_scale, 0.0)

    dx_tot = dx_tot + dx_st_raw * (dt_k * s_scale)[:, None]
    tl.store(
        dx_ptr
        + pid_b * stride_dx_b
        + k_pos[:, None] * stride_dx_l
        + pid_h * stride_dx_h
        + p_offs[None, :] * stride_dx_p,
        dx_tot,
        mask=kp_mask,
    )

    dx_st_dot_x = tl.sum(tl.where(kp_mask, dx_st_raw * x_k, 0.0), axis=1)
    ddt_k = ddt_diag_k + dx_st_dot_x * s_scale
    ddA_st_k = dx_st_dot_x * (dt_k * s_scale)
    if SINGLE_P_TILE:
        tl.store(ddt_out_ptr + dt_base + k_offs * stride_dt_q, ddt_k, mask=k_valid)
    else:
        tl.atomic_add(ddt_out_ptr + dt_base + k_offs * stride_dt_q, ddt_k, mask=k_valid)
    tl.atomic_add(ddA_cs_ptr + dt_base + k_offs * stride_dt_q, -ddA_st_k, mask=k_valid)
    ddA_st_sum = tl.sum(tl.where(k_valid, ddA_st_k, 0.0), axis=0)
    tl.atomic_add(ddA_cs_ptr + dt_base + last_q * stride_dt_q, ddA_st_sum)


@triton.jit
def _ssd_chunk_scan_bwd_dC_kernel(
    dout_ptr,
    b_ptr,
    c_ptr,
    dcb_ptr,
    dA_cs_ptr,
    prev_states_ptr,
    seq_idx_ptr,
    dc_ptr,
    ddA_cs_ptr,
    seqlen,
    chunk_size,
    headdim,
    dstate,
    nheads_ngroups_ratio,
    n_m_tiles,
    n_n_tiles,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_q,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_dc_b,
    stride_dc_l,
    stride_dc_g,
    stride_dc_n,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_cm = tl.program_id(1)
    pid_c = (pid_cm // n_m_tiles).to(tl.int64)
    pid_m = pid_cm % n_m_tiles
    pid_gn = tl.program_id(2)
    pid_g = (pid_gn // n_n_tiles).to(tl.int64)
    pid_n = (pid_gn % n_n_tiles).to(tl.int64)

    if pid_c * chunk_size + pid_m * BLOCK_Q >= seqlen:
        return

    m_offs = (pid_m * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    n_offs = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_pos = pid_c * chunk_size + m_offs
    m_valid = (m_offs < chunk_size) & (m_pos < seqlen)
    n_valid = n_offs < dstate

    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    dc_acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
    k_limit = (pid_m + 1) * BLOCK_Q
    for k0 in range(0, k_limit, BLOCK_Q):
        k_offs = (k0 + tl.arange(0, BLOCK_Q)).to(tl.int64)
        k_pos = pid_c * chunk_size + k_offs
        k_valid = (k_offs < chunk_size) & (k_pos < seqlen)
        dcb_mk = tl.load(
            dcb_ptr + cb_base + m_offs[:, None] * stride_cb_m + k_offs[None, :] * stride_cb_k,
            mask=m_valid[:, None] & k_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        b_kn = tl.load(
            b_ptr
            + pid_b * stride_b_b
            + k_pos[:, None] * stride_b_l
            + pid_g * stride_b_g
            + n_offs[None, :] * stride_b_n,
            mask=k_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        dc_acc = tl.dot(dcb_mk, b_kn, dc_acc, out_dtype=tl.float32)

    mn_mask = m_valid[:, None] & n_valid[None, :]
    c_mn = tl.load(
        c_ptr + pid_b * stride_c_b + m_pos[:, None] * stride_c_l + pid_g * stride_c_g + n_offs[None, :] * stride_c_n,
        mask=mn_mask,
        other=0.0,
    ).to(DOT_DTYPE)

    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * chunk_size) * stride_seq_l)
        prev_pos = tl.maximum(pid_c * chunk_size - 1, 0)
        seq_prev = tl.load(seq_idx_ptr + pid_b * stride_seq_b + prev_pos * stride_seq_l, mask=pid_c > 0, other=-1)
        carry = (pid_c == 0) | (seq_start == seq_prev)
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + m_pos * stride_seq_l, mask=m_valid, other=-1)
        off_ok = (seq_m == seq_start) & carry

    for r in range(nheads_ngroups_ratio):
        h = pid_g * nheads_ngroups_ratio + r
        da_base = pid_b * stride_da_b + h * stride_da_h + pid_c * stride_da_c
        dA_m = tl.load(dA_cs_ptr + da_base + m_offs * stride_da_q, mask=m_valid, other=0.0)
        off_scale = tl.exp(dA_m)
        if HAS_SEQ_IDX:
            off_scale = tl.where(off_ok, off_scale, 0.0)
        off_scale = tl.where(m_valid, off_scale, 0.0)

        dc_off_h = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
        for p0 in range(0, headdim, BLOCK_P):
            p_offs = (p0 + tl.arange(0, BLOCK_P)).to(tl.int64)
            p_valid = p_offs < headdim
            do_mp = tl.load(
                dout_ptr
                + pid_b * stride_do_b
                + m_pos[:, None] * stride_do_l
                + h * stride_do_h
                + p_offs[None, :] * stride_do_p,
                mask=m_valid[:, None] & p_valid[None, :],
                other=0.0,
            ).to(tl.float32)
            do_scaled = (do_mp * off_scale[:, None]).to(DOT_DTYPE)
            pst_pn = tl.load(
                prev_states_ptr
                + pid_b * stride_st_b
                + pid_c * stride_st_c
                + h * stride_st_h
                + p_offs[:, None] * stride_st_p
                + n_offs[None, :] * stride_st_n,
                mask=p_valid[:, None] & n_valid[None, :],
                other=0.0,
            ).to(DOT_DTYPE)
            dc_off_h = tl.dot(do_scaled, pst_pn, dc_off_h, out_dtype=tl.float32)

        dc_acc = dc_acc + dc_off_h
        ddA_off_part = tl.sum(tl.where(mn_mask, dc_off_h * c_mn.to(tl.float32), 0.0), axis=1)
        tl.atomic_add(ddA_cs_ptr + da_base + m_offs * stride_da_q, ddA_off_part, mask=m_valid)

    tl.store(
        dc_ptr
        + pid_b * stride_dc_b
        + m_pos[:, None] * stride_dc_l
        + pid_g * stride_dc_g
        + n_offs[None, :] * stride_dc_n,
        dc_acc,
        mask=mn_mask,
    )


@triton.jit
def _ssd_chunk_state_bwd_dB_kernel(
    x_ptr,
    c_ptr,
    dcb_ptr,
    dt_ptr,
    dA_cs_ptr,
    dnew_states_ptr,
    seq_idx_ptr,
    db_ptr,
    seqlen,
    chunk_size,
    headdim,
    dstate,
    nheads_ngroups_ratio,
    n_k_tiles,
    n_n_tiles,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_db_b,
    stride_db_l,
    stride_db_g,
    stride_db_n,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_ck = tl.program_id(1)
    pid_c = (pid_ck // n_k_tiles).to(tl.int64)
    pid_k = pid_ck % n_k_tiles
    pid_gn = tl.program_id(2)
    pid_g = (pid_gn // n_n_tiles).to(tl.int64)
    pid_n = (pid_gn % n_n_tiles).to(tl.int64)

    if pid_c * chunk_size + pid_k * BLOCK_Q >= seqlen:
        return

    k_offs = (pid_k * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    n_offs = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    k_pos = pid_c * chunk_size + k_offs
    k_valid = (k_offs < chunk_size) & (k_pos < seqlen)
    n_valid = n_offs < dstate

    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    db_acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
    for m0 in range(pid_k * BLOCK_Q, chunk_size, BLOCK_Q):
        m_offs = (m0 + tl.arange(0, BLOCK_Q)).to(tl.int64)
        m_pos = pid_c * chunk_size + m_offs
        m_valid = (m_offs < chunk_size) & (m_pos < seqlen)
        dcb_mk = tl.load(
            dcb_ptr + cb_base + m_offs[:, None] * stride_cb_m + k_offs[None, :] * stride_cb_k,
            mask=m_valid[:, None] & k_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        c_mn = tl.load(
            c_ptr
            + pid_b * stride_c_b
            + m_pos[:, None] * stride_c_l
            + pid_g * stride_c_g
            + n_offs[None, :] * stride_c_n,
            mask=m_valid[:, None] & n_valid[None, :],
            other=0.0,
        ).to(DOT_DTYPE)
        db_acc = tl.dot(tl.trans(dcb_mk), c_mn, db_acc, out_dtype=tl.float32)

    last_q = tl.minimum(chunk_size, seqlen - pid_c * chunk_size) - 1
    if HAS_SEQ_IDX:
        seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * chunk_size + last_q) * stride_seq_l)
        seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + k_pos * stride_seq_l, mask=k_valid, other=-1)
        s_ok = seq_k == seq_last

    for r in range(nheads_ngroups_ratio):
        h = pid_g * nheads_ngroups_ratio + r
        dt_base = pid_b * stride_dt_b + h * stride_dt_h + pid_c * stride_dt_c
        dA_last = tl.load(dA_cs_ptr + dt_base + last_q * stride_dt_q)
        dA_k = tl.load(dA_cs_ptr + dt_base + k_offs * stride_dt_q, mask=k_valid, other=0.0)
        dt_k = tl.load(dt_ptr + dt_base + k_offs * stride_dt_q, mask=k_valid, other=0.0)
        scale = tl.exp(tl.minimum(dA_last - dA_k, 0.0)) * dt_k
        if HAS_SEQ_IDX:
            scale = tl.where(s_ok, scale, 0.0)
        scale = tl.where(k_valid, scale, 0.0)

        for p0 in range(0, headdim, BLOCK_P):
            p_offs = (p0 + tl.arange(0, BLOCK_P)).to(tl.int64)
            p_valid = p_offs < headdim
            x_kp = tl.load(
                x_ptr
                + pid_b * stride_x_b
                + k_pos[:, None] * stride_x_l
                + h * stride_x_h
                + p_offs[None, :] * stride_x_p,
                mask=k_valid[:, None] & p_valid[None, :],
                other=0.0,
            ).to(tl.float32)
            x_scaled = (x_kp * scale[:, None]).to(DOT_DTYPE)
            dst_pn = tl.load(
                dnew_states_ptr
                + pid_b * stride_st_b
                + pid_c * stride_st_c
                + h * stride_st_h
                + p_offs[:, None] * stride_st_p
                + n_offs[None, :] * stride_st_n,
                mask=p_valid[:, None] & n_valid[None, :],
                other=0.0,
            ).to(DOT_DTYPE)
            db_acc = tl.dot(x_scaled, dst_pn, db_acc, out_dtype=tl.float32)

    tl.store(
        db_ptr
        + pid_b * stride_db_b
        + k_pos[:, None] * stride_db_l
        + pid_g * stride_db_g
        + n_offs[None, :] * stride_db_n,
        db_acc,
        mask=k_valid[:, None] & n_valid[None, :],
    )


@triton.jit
def _ssd_chunk_cumsum_bwd_kernel(
    ddA_cs_ptr,
    ddt_out_ptr,
    dt_out_ptr,
    dt_raw_ptr,
    A_ptr,
    dt_bias_ptr,
    ddt_raw_ptr,
    dA_ptr,
    ddt_bias_ptr,
    seqlen,
    chunk_size,
    dt_min,
    dt_max,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_dtr_b,
    stride_dtr_l,
    stride_dtr_h,
    stride_ddtr_b,
    stride_ddtr_l,
    stride_ddtr_h,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_h = tl.program_id(2).to(tl.int64)

    q = tl.arange(0, BLOCK_Q)
    q64 = q.to(tl.int64)
    pos = pid_c * chunk_size + q64
    mask = (q < chunk_size) & (pos < seqlen)

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    ddA_cs_vec = tl.load(ddA_cs_ptr + dt_base + q64 * stride_dt_q, mask=mask, other=0.0)
    ddA = tl.cumsum(ddA_cs_vec, axis=0, reverse=True)
    ddA = tl.where(mask, ddA, 0.0)

    dt_out_vec = tl.load(dt_out_ptr + dt_base + q64 * stride_dt_q, mask=mask, other=0.0)
    ddt_out_vec = tl.load(ddt_out_ptr + dt_base + q64 * stride_dt_q, mask=mask, other=0.0)
    a_val = tl.load(A_ptr + pid_h).to(tl.float32)

    ddt_eff = ddt_out_vec + ddA * a_val
    dA_part = tl.sum(tl.where(mask, ddA * dt_out_vec, 0.0), axis=0)
    tl.atomic_add(dA_ptr + pid_h, dA_part)

    dt_pre = tl.load(
        dt_raw_ptr + pid_b * stride_dtr_b + pos * stride_dtr_l + pid_h * stride_dtr_h, mask=mask, other=0.0
    ).to(tl.float32)
    if HAS_DT_BIAS:
        dt_pre = dt_pre + tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    dt_sp = dt_pre
    if DT_SOFTPLUS:
        dt_sp = tl.where(dt_pre <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(dt_pre, 20.0))), dt_pre)

    in_bounds = (dt_sp >= dt_min) & (dt_sp <= dt_max)
    ddt_sp = tl.where(in_bounds, ddt_eff, 0.0)
    ddt_pre = ddt_sp
    if DT_SOFTPLUS:
        ddt_pre = ddt_sp * tl.sigmoid(dt_pre)
    ddt_pre = tl.where(mask, ddt_pre, 0.0)

    tl.store(
        ddt_raw_ptr + pid_b * stride_ddtr_b + pos * stride_ddtr_l + pid_h * stride_ddtr_h,
        ddt_pre,
        mask=mask,
    )
    if HAS_DT_BIAS:
        ddt_bias_part = tl.sum(ddt_pre, axis=0)
        tl.atomic_add(ddt_bias_ptr + pid_h, ddt_bias_part)


def _ssd_forward_triton(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None,
):
    batch, seqlen, nheads, headdim = hidden_states.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    ratio = nheads // ngroups
    dot_dtype = _triton_dot_dtype(hidden_states.dtype)

    block_q_cs = max(16, triton.next_power_of_2(chunk_size))
    block_q = min(64, max(16, triton.next_power_of_2(chunk_size)))
    block_p = min(64, max(16, triton.next_power_of_2(headdim)))
    block_n = min(64, max(16, triton.next_power_of_2(dstate)))
    n_p_tiles = triton.cdiv(headdim, block_p)
    n_n_tiles = triton.cdiv(dstate, block_n)
    n_m_tiles = triton.cdiv(chunk_size, block_q)

    dev_idx = hidden_states.device.index if hidden_states.device.index is not None else 0
    is_low_prec = hidden_states.dtype in (torch.bfloat16, torch.float16)
    full_tile = block_q >= 64 and block_p >= 64 and block_n >= 64
    cs_warps, cs_stages = _ssd_launch_cfg(dev_idx, "cumsum", is_low_prec, full_tile)
    dot_s_warps, dot_s_stages = _ssd_launch_cfg(dev_idx, "dot_simple", is_low_prec, full_tile)
    sp_warps, sp_stages = _ssd_launch_cfg(dev_idx, "state_pass", is_low_prec, full_tile)
    scan_warps, scan_stages = _ssd_launch_cfg(dev_idx, "dot_scan", is_low_prec, full_tile)

    x_c = hidden_states.contiguous()
    dt_c = dt.contiguous()
    b_c = B.contiguous()
    c_c = C.contiguous()
    a_c = A.float().contiguous()
    dt_out = torch.empty((batch, nheads, nchunks, chunk_size), device=x_c.device, dtype=torch.float32)
    dA_cs = torch.empty_like(dt_out)

    _ssd_chunk_cumsum_fwd_kernel[(batch, nchunks, nheads)](
        dt_c,
        a_c,
        dt_bias.float().contiguous() if dt_bias is not None else a_c,
        dt_out,
        dA_cs,
        seqlen,
        chunk_size,
        nheads,
        float(dt_limit[0]),
        float(dt_limit[1]),
        dt_c.stride(0),
        dt_c.stride(1),
        dt_c.stride(2),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        HAS_DT_BIAS=dt_bias is not None,
        DT_SOFTPLUS=dt_softplus,
        BLOCK_Q=block_q_cs,
        num_warps=cs_warps,
        num_stages=cs_stages,
    )

    seq_c = seq_idx.to(torch.int32).contiguous() if seq_idx is not None else None
    seq_stride_b = seq_c.stride(0) if seq_c is not None else 0
    seq_stride_l = seq_c.stride(1) if seq_c is not None else 0
    seq_dummy = seq_c if seq_c is not None else dt_out

    # [B, H, C, P, N] layout keeps chunks of the same head contiguous in L2 during state passing.
    states = torch.empty((batch, nheads, nchunks, headdim, dstate), device=x_c.device, dtype=x_c.dtype)
    _ssd_chunk_state_fwd_kernel[(batch, nchunks, nheads * n_p_tiles * n_n_tiles)](
        x_c,
        b_c,
        dt_out,
        dA_cs,
        seq_dummy,
        states,
        seqlen,
        chunk_size,
        headdim,
        dstate,
        ratio,
        n_p_tiles,
        n_n_tiles,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        x_c.stride(3),
        b_c.stride(0),
        b_c.stride(1),
        b_c.stride(2),
        b_c.stride(3),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        seq_stride_b,
        seq_stride_l,
        states.stride(0),
        states.stride(2),
        states.stride(1),
        states.stride(3),
        states.stride(4),
        HAS_SEQ_IDX=seq_c is not None,
        DOT_DTYPE=dot_dtype,
        BLOCK_Q=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
        num_warps=dot_s_warps,
        num_stages=dot_s_stages,
    )

    final_state = torch.empty((batch, nheads, headdim, dstate), device=x_c.device, dtype=torch.float32)
    dim_pn = headdim * dstate
    block_d = min(512, max(16, triton.next_power_of_2(dim_pn)))
    init_c = initial_states.float().contiguous() if initial_states is not None else final_state
    # In-place state passing overwrites chunk_states with prev_states, halving transient state HBM.
    _ssd_state_passing_fwd_kernel[(batch, nheads, triton.cdiv(dim_pn, block_d))](
        states,
        dA_cs,
        init_c,
        seq_dummy,
        states,
        final_state,
        nchunks,
        seqlen,
        chunk_size,
        dim_pn,
        states.stride(0),
        states.stride(2),
        states.stride(1),
        1,
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        init_c.stride(0),
        init_c.stride(1),
        1,
        seq_stride_b,
        seq_stride_l,
        HAS_INIT=initial_states is not None,
        HAS_SEQ_IDX=seq_c is not None,
        BLOCK_D=block_d,
        num_warps=sp_warps,
        num_stages=sp_stages,
    )
    prev_states = states

    cb = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=x_c.device, dtype=x_c.dtype)
    _ssd_bmm_cb_fwd_kernel[(batch, nchunks * n_m_tiles * n_m_tiles, ngroups)](
        c_c,
        b_c,
        cb,
        seqlen,
        chunk_size,
        dstate,
        n_m_tiles,
        c_c.stride(0),
        c_c.stride(1),
        c_c.stride(2),
        c_c.stride(3),
        b_c.stride(0),
        b_c.stride(1),
        b_c.stride(2),
        b_c.stride(3),
        cb.stride(0),
        cb.stride(1),
        cb.stride(2),
        cb.stride(3),
        cb.stride(4),
        DOT_DTYPE=dot_dtype,
        BLOCK_Q=block_q,
        BLOCK_N=block_n,
        num_warps=dot_s_warps,
        num_stages=dot_s_stages,
    )

    out = torch.empty((batch, seqlen, nheads, headdim), device=x_c.device, dtype=torch.float32)
    d_c = D.float().contiguous() if D is not None else a_c
    _ssd_chunk_scan_fwd_kernel[(batch, nchunks * n_m_tiles, nheads * n_p_tiles)](
        x_c,
        cb,
        c_c,
        dt_out,
        dA_cs,
        prev_states,
        d_c,
        seq_dummy,
        out,
        seqlen,
        chunk_size,
        headdim,
        dstate,
        ratio,
        n_m_tiles,
        n_p_tiles,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        x_c.stride(3),
        cb.stride(0),
        cb.stride(1),
        cb.stride(2),
        cb.stride(3),
        cb.stride(4),
        c_c.stride(0),
        c_c.stride(1),
        c_c.stride(2),
        c_c.stride(3),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        prev_states.stride(0),
        prev_states.stride(2),
        prev_states.stride(1),
        prev_states.stride(3),
        prev_states.stride(4),
        seq_stride_b,
        seq_stride_l,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        HAS_D=D is not None,
        HAS_SEQ_IDX=seq_c is not None,
        DOT_DTYPE=dot_dtype,
        BLOCK_M=block_q,
        BLOCK_K=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
        num_warps=scan_warps,
        num_stages=scan_stages,
    )
    return out, final_state, dt_out, dA_cs, prev_states


def _ssd_backward_triton(
    dout: torch.Tensor,
    dfinal_state: torch.Tensor | None,
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    dt_out: torch.Tensor,
    dA_cs: torch.Tensor,
    prev_states: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None,
    needs_init_grad: bool,
    init_dtype: torch.dtype | None = None,
):
    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    ratio = nheads // ngroups
    dot_dtype = _triton_dot_dtype(x.dtype)

    block_q_cs = max(16, triton.next_power_of_2(chunk_size))
    block_q = min(64, max(16, triton.next_power_of_2(chunk_size)))
    block_p = min(64, max(16, triton.next_power_of_2(headdim)))
    block_n = min(64, max(16, triton.next_power_of_2(dstate)))
    n_p_tiles = triton.cdiv(headdim, block_p)
    n_n_tiles = triton.cdiv(dstate, block_n)
    n_m_tiles = triton.cdiv(chunk_size, block_q)

    dev_idx = x.device.index if x.device.index is not None else 0
    is_low_prec = x.dtype in (torch.bfloat16, torch.float16)
    full_tile = block_q >= 64 and block_p >= 64 and block_n >= 64
    cs_warps, cs_stages = _ssd_launch_cfg(dev_idx, "cumsum", is_low_prec, full_tile)
    dot_s_warps, dot_s_stages = _ssd_launch_cfg(dev_idx, "dot_simple", is_low_prec, full_tile)
    dot_h_warps, dot_h_stages = _ssd_launch_cfg(dev_idx, "dot_heavy", is_low_prec, full_tile)
    sp_warps, sp_stages = _ssd_launch_cfg(dev_idx, "state_pass", is_low_prec, full_tile)

    x_c = x.contiguous()
    do_c = dout.contiguous()
    dt_raw_c = dt_raw.contiguous()
    b_c = B.contiguous()
    c_c = C.contiguous()
    a_c = A.float().contiguous()
    d_c = D.float().contiguous() if D is not None else a_c
    dt_bias_c = dt_bias.float().contiguous() if dt_bias is not None else a_c
    seq_c = seq_idx.to(torch.int32).contiguous() if seq_idx is not None else None
    seq_stride_b = seq_c.stride(0) if seq_c is not None else 0
    seq_stride_l = seq_c.stride(1) if seq_c is not None else 0
    seq_dummy = seq_c if seq_c is not None else dt_out

    dstates = torch.empty_like(prev_states)
    _ssd_chunk_scan_bwd_dstates_kernel[(batch, nchunks, nheads * n_p_tiles * n_n_tiles)](
        do_c,
        c_c,
        dA_cs,
        seq_dummy,
        dstates,
        seqlen,
        chunk_size,
        headdim,
        dstate,
        ratio,
        n_p_tiles,
        n_n_tiles,
        do_c.stride(0),
        do_c.stride(1),
        do_c.stride(2),
        do_c.stride(3),
        c_c.stride(0),
        c_c.stride(1),
        c_c.stride(2),
        c_c.stride(3),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        seq_stride_b,
        seq_stride_l,
        dstates.stride(0),
        dstates.stride(2),
        dstates.stride(1),
        dstates.stride(3),
        dstates.stride(4),
        HAS_SEQ_IDX=seq_c is not None,
        DOT_DTYPE=dot_dtype,
        BLOCK_Q=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
        num_warps=dot_s_warps,
        num_stages=dot_s_stages,
    )

    # B2: In-place reverse state passing -> dnew_states, dinit, and ddA_last_pass
    ddA_cs = torch.zeros_like(dA_cs)
    dim_pn = headdim * dstate
    block_d = min(512, max(16, triton.next_power_of_2(dim_pn)))
    dfinal_c = (
        dfinal_state.float().contiguous()
        if dfinal_state is not None
        else torch.empty((1, 1, 1, 1), device=x_c.device, dtype=torch.float32)
    )
    dinit = (
        torch.empty((batch, nheads, headdim, dstate), device=x_c.device, dtype=torch.float32)
        if needs_init_grad
        else dfinal_c
    )
    init_stride_b = dinit.stride(0) if needs_init_grad else dfinal_c.stride(0)
    init_stride_h = dinit.stride(1) if needs_init_grad else dfinal_c.stride(1)
    _ssd_state_passing_bwd_kernel[(batch, nheads, triton.cdiv(dim_pn, block_d))](
        dstates,
        prev_states,
        dA_cs,
        dfinal_c,
        seq_dummy,
        dinit,
        ddA_cs,
        nchunks,
        seqlen,
        chunk_size,
        dim_pn,
        dstates.stride(0),
        dstates.stride(2),
        dstates.stride(1),
        1,
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        init_stride_b,
        init_stride_h,
        1,
        seq_stride_b,
        seq_stride_l,
        HAS_DFINAL=dfinal_state is not None,
        HAS_DINIT=needs_init_grad,
        HAS_SEQ_IDX=seq_c is not None,
        BLOCK_D=block_d,
        num_warps=sp_warps,
        num_stages=sp_stages,
    )
    dnew_states = dstates

    # B3: Per-group CB, dCB, and intra-chunk ddA_diag
    cb = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=x_c.device, dtype=x_c.dtype)
    dcb = torch.empty_like(cb)
    _ssd_bmm_cb_bwd_kernel[(batch, nchunks * n_m_tiles * n_m_tiles, ngroups)](
        x_c,
        do_c,
        b_c,
        c_c,
        dt_out,
        dA_cs,
        seq_dummy,
        cb,
        dcb,
        ddA_cs,
        seqlen,
        chunk_size,
        headdim,
        dstate,
        ratio,
        n_m_tiles,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        x_c.stride(3),
        do_c.stride(0),
        do_c.stride(1),
        do_c.stride(2),
        do_c.stride(3),
        b_c.stride(0),
        b_c.stride(1),
        b_c.stride(2),
        b_c.stride(3),
        c_c.stride(0),
        c_c.stride(1),
        c_c.stride(2),
        c_c.stride(3),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        seq_stride_b,
        seq_stride_l,
        cb.stride(0),
        cb.stride(1),
        cb.stride(2),
        cb.stride(3),
        cb.stride(4),
        HAS_SEQ_IDX=seq_c is not None,
        DOT_DTYPE=dot_dtype,
        BLOCK_Q=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
        num_warps=dot_h_warps,
        num_stages=dot_h_stages,
    )

    # B4: dx, ddt_out, ddA_st, and dD
    dx = torch.empty_like(x_c)
    ddt_out = torch.empty_like(dt_out) if n_p_tiles == 1 else torch.zeros_like(dt_out)
    dD_buf = torch.zeros((nheads,), device=x_c.device, dtype=torch.float32) if D is not None else a_c
    _ssd_chunk_scan_bwd_dx_kernel[(batch, nchunks * n_m_tiles, nheads * n_p_tiles)](
        x_c,
        do_c,
        b_c,
        cb,
        dt_out,
        dA_cs,
        dnew_states,
        d_c,
        seq_dummy,
        dx,
        ddt_out,
        ddA_cs,
        dD_buf,
        seqlen,
        chunk_size,
        headdim,
        dstate,
        ratio,
        n_m_tiles,
        n_p_tiles,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        x_c.stride(3),
        do_c.stride(0),
        do_c.stride(1),
        do_c.stride(2),
        do_c.stride(3),
        b_c.stride(0),
        b_c.stride(1),
        b_c.stride(2),
        b_c.stride(3),
        cb.stride(0),
        cb.stride(1),
        cb.stride(2),
        cb.stride(3),
        cb.stride(4),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        dnew_states.stride(0),
        dnew_states.stride(2),
        dnew_states.stride(1),
        dnew_states.stride(3),
        dnew_states.stride(4),
        seq_stride_b,
        seq_stride_l,
        dx.stride(0),
        dx.stride(1),
        dx.stride(2),
        dx.stride(3),
        HAS_D=D is not None,
        HAS_SEQ_IDX=seq_c is not None,
        SINGLE_P_TILE=n_p_tiles == 1,
        DOT_DTYPE=dot_dtype,
        BLOCK_Q=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
        num_warps=dot_h_warps,
        num_stages=dot_h_stages,
    )
    del cb

    dC = torch.empty_like(c_c)
    _ssd_chunk_scan_bwd_dC_kernel[(batch, nchunks * n_m_tiles, ngroups * n_n_tiles)](
        do_c,
        b_c,
        c_c,
        dcb,
        dA_cs,
        prev_states,
        seq_dummy,
        dC,
        ddA_cs,
        seqlen,
        chunk_size,
        headdim,
        dstate,
        ratio,
        n_m_tiles,
        n_n_tiles,
        do_c.stride(0),
        do_c.stride(1),
        do_c.stride(2),
        do_c.stride(3),
        b_c.stride(0),
        b_c.stride(1),
        b_c.stride(2),
        b_c.stride(3),
        c_c.stride(0),
        c_c.stride(1),
        c_c.stride(2),
        c_c.stride(3),
        dcb.stride(0),
        dcb.stride(1),
        dcb.stride(2),
        dcb.stride(3),
        dcb.stride(4),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        prev_states.stride(0),
        prev_states.stride(2),
        prev_states.stride(1),
        prev_states.stride(3),
        prev_states.stride(4),
        seq_stride_b,
        seq_stride_l,
        dC.stride(0),
        dC.stride(1),
        dC.stride(2),
        dC.stride(3),
        HAS_SEQ_IDX=seq_c is not None,
        DOT_DTYPE=dot_dtype,
        BLOCK_Q=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
        num_warps=dot_h_warps,
        num_stages=dot_h_stages,
    )

    dB = torch.empty_like(b_c)
    _ssd_chunk_state_bwd_dB_kernel[(batch, nchunks * n_m_tiles, ngroups * n_n_tiles)](
        x_c,
        c_c,
        dcb,
        dt_out,
        dA_cs,
        dnew_states,
        seq_dummy,
        dB,
        seqlen,
        chunk_size,
        headdim,
        dstate,
        ratio,
        n_m_tiles,
        n_n_tiles,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        x_c.stride(3),
        c_c.stride(0),
        c_c.stride(1),
        c_c.stride(2),
        c_c.stride(3),
        dcb.stride(0),
        dcb.stride(1),
        dcb.stride(2),
        dcb.stride(3),
        dcb.stride(4),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        dnew_states.stride(0),
        dnew_states.stride(2),
        dnew_states.stride(1),
        dnew_states.stride(3),
        dnew_states.stride(4),
        seq_stride_b,
        seq_stride_l,
        dB.stride(0),
        dB.stride(1),
        dB.stride(2),
        dB.stride(3),
        HAS_SEQ_IDX=seq_c is not None,
        DOT_DTYPE=dot_dtype,
        BLOCK_Q=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
        num_warps=dot_h_warps,
        num_stages=dot_h_stages,
    )
    del dcb, dnew_states, dstates

    # B6: reverse cumsum on ddA_cs + dt softplus/clamp chain rule -> ddt_raw, dA, ddt_bias
    ddt_raw = torch.empty_like(dt_raw_c)
    dA_buf = torch.zeros((nheads,), device=x_c.device, dtype=torch.float32)
    ddt_bias_buf = torch.zeros((nheads,), device=x_c.device, dtype=torch.float32) if dt_bias is not None else dA_buf
    _ssd_chunk_cumsum_bwd_kernel[(batch, nchunks, nheads)](
        ddA_cs,
        ddt_out,
        dt_out,
        dt_raw_c,
        a_c,
        dt_bias_c,
        ddt_raw,
        dA_buf,
        ddt_bias_buf,
        seqlen,
        chunk_size,
        float(dt_limit[0]),
        float(dt_limit[1]),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        dt_raw_c.stride(0),
        dt_raw_c.stride(1),
        dt_raw_c.stride(2),
        ddt_raw.stride(0),
        ddt_raw.stride(1),
        ddt_raw.stride(2),
        HAS_DT_BIAS=dt_bias is not None,
        DT_SOFTPLUS=dt_softplus,
        BLOCK_Q=block_q_cs,
        num_warps=cs_warps,
        num_stages=cs_stages,
    )

    return (
        dx,
        ddt_raw,
        dA_buf.to(A.dtype),
        dB,
        dC,
        None if D is None else dD_buf.to(D.dtype),
        None if dt_bias is None else ddt_bias_buf.to(dt_bias.dtype),
        None if not needs_init_grad else dinit.to(init_dtype or x.dtype),
    )


def _ssd_backward_chunked(
    dout: torch.Tensor,
    dfinal_state: torch.Tensor | None,
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    dt_out: torch.Tensor,
    dA_cs: torch.Tensor,
    prev_states: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None,
    needs_init_grad: bool,
    init_dtype: torch.dtype | None = None,
):
    """Exact PyTorch chunk-tiled backward fallback for CPU unit tests."""
    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    ratio = nheads // ngroups
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    pad_size = nchunks * chunk_size - seqlen

    def _pad_chunk(t: torch.Tensor) -> torch.Tensor:
        if pad_size > 0:
            t = F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad_size))
        return t.reshape(batch, nchunks, chunk_size, *t.shape[2:])

    x_c = _pad_chunk(x.float())
    dout_c = _pad_chunk(dout.float())
    b_c = _pad_chunk(B.float())
    c_c = _pad_chunk(C.float())
    dt_c = dt_out.permute(0, 2, 3, 1)
    dA_c = dA_cs.permute(0, 2, 1, 3)
    seq_p = (
        F.pad(seq_idx, (0, pad_size), value=-1).reshape(batch, nchunks, chunk_size) if seq_idx is not None else None
    )

    exp_dA = torch.exp(dA_c).permute(0, 1, 3, 2)
    if seq_p is not None:
        seq_start = seq_p[:, :, :1]
        same_start = seq_p == seq_start
        prev_end = F.pad(seq_p[:, :-1, -1:], (0, 0, 1, 0), value=-2)
        carry_mask = torch.cat([torch.ones_like(same_start[:, :1, :1]), seq_start[:, 1:] == prev_end[:, 1:]], dim=1)
        exp_dA_off = exp_dA * (same_start & carry_mask).unsqueeze(-1)
    else:
        carry_mask = None
        exp_dA_off = exp_dA

    dout_off_g = (dout_c * exp_dA_off.unsqueeze(-1)).reshape(batch, nchunks, chunk_size, ngroups, ratio, headdim)
    dprev_local = torch.einsum("bcqgkp,bcqgn->bcgkpn", dout_off_g, c_c).reshape(
        batch, nchunks, nheads, headdim, dstate
    )

    dnew_states = torch.empty_like(prev_states)
    running = (
        torch.zeros((batch, nheads, headdim, dstate), device=x.device, dtype=torch.float32)
        if dfinal_state is None
        else dfinal_state.float().clone()
    )
    for c_idx in range(nchunks - 1, -1, -1):
        dnew_states[:, c_idx] = running
        last_q = min(chunk_size, seqlen - c_idx * chunk_size) - 1
        decay = torch.exp(dA_c[:, c_idx, :, last_q])
        if seq_p is not None:
            same = (seq_p[:, c_idx, 0] == seq_p[:, c_idx, last_q]) & carry_mask[:, c_idx, 0]
            decay = decay * same.unsqueeze(-1)
        running = dprev_local[:, c_idx] + running * decay[:, :, None, None]
    dinit = running if needs_init_grad else None

    dx_c = torch.empty_like(x_c)
    ddt_out_c = torch.empty((batch, nchunks, chunk_size, nheads), device=x.device, dtype=torch.float32)
    ddA_cs_c = torch.empty((batch, nchunks, nheads, chunk_size), device=x.device, dtype=torch.float32)
    db_c = torch.empty((batch, nchunks, chunk_size, ngroups, dstate), device=x.device, dtype=torch.float32)
    dc_c = torch.empty((batch, nchunks, chunk_size, ngroups, dstate), device=x.device, dtype=torch.float32)

    q_idx = torch.arange(chunk_size, device=x.device)
    causal = q_idx[:, None] >= q_idx[None, :]
    d_param = D.float() if D is not None else None

    for c_idx in range(nchunks):
        last_q = min(chunk_size, seqlen - c_idx * chunk_size) - 1
        xc, doc, bc, cc = x_c[:, c_idx], dout_c[:, c_idx], b_c[:, c_idx], c_c[:, c_idx]
        dtc, dAc = dt_c[:, c_idx], dA_c[:, c_idx]
        pst_g = prev_states[:, c_idx].float().reshape(batch, ngroups, ratio, headdim, dstate)
        dnst_g = dnew_states[:, c_idx].float().reshape(batch, ngroups, ratio, headdim, dstate)

        e_off = exp_dA_off[:, c_idx]
        y_off_h = torch.einsum("bqgn,bgkpn->bqgkp", cc, pst_g).reshape(batch, chunk_size, nheads, headdim)
        ddA_off = (doc * y_off_h).sum(dim=-1) * e_off
        dc_off = torch.einsum(
            "bqgkp,bgkpn->bqgn",
            (doc * e_off.unsqueeze(-1)).reshape(batch, chunk_size, ngroups, ratio, headdim),
            pst_g,
        )

        s_scale = torch.exp(torch.clamp(dAc[:, :, last_q : last_q + 1] - dAc, max=0.0)).permute(0, 2, 1)
        if seq_p is not None:
            s_scale = s_scale * (seq_p[:, c_idx] == seq_p[:, c_idx, last_q : last_q + 1]).unsqueeze(-1)
        xdt_s = (xc * (dtc * s_scale).unsqueeze(-1)).reshape(batch, chunk_size, ngroups, ratio, headdim)
        db_st = torch.einsum("bqgkp,bgkpn->bqgn", xdt_s, dnst_g)
        dx_st_raw = torch.einsum("bqgn,bgkpn->bqgkp", bc, dnst_g).reshape(batch, chunk_size, nheads, headdim)
        dx_st = dx_st_raw * (dtc * s_scale).unsqueeze(-1)
        dx_st_dot_x = (dx_st_raw * xc).sum(dim=-1)
        ddt_st = dx_st_dot_x * s_scale
        ddA_st_term = dx_st_dot_x * (dtc * s_scale)

        cb = torch.einsum("bqgn,bsgn->bqsg", cc, bc)
        diff = torch.where(causal[None, None], dAc[:, :, :, None] - dAc[:, :, None, :], -1e9)
        L = torch.where(causal[None, None], torch.exp(diff), 0.0).permute(0, 2, 3, 1)
        if seq_p is not None:
            L = L * (seq_p[:, c_idx, :, None] == seq_p[:, c_idx, None, :]).unsqueeze(-1)
        cb_h = cb.repeat_interleave(ratio, dim=-1)
        M = cb_h * L
        xdt = xc * dtc.unsqueeze(-1)
        dxdt_diag = torch.einsum("bqsh,bqhp->bshp", M, doc)
        dx_diag = dxdt_diag * dtc.unsqueeze(-1)
        ddt_diag = (dxdt_diag * xc).sum(dim=-1)

        dM = torch.einsum("bqhp,bshp->bqsh", doc, xdt)
        dCB = (dM * L).reshape(batch, chunk_size, chunk_size, ngroups, ratio).sum(dim=-1)
        dc_diag = torch.einsum("bqsg,bsgn->bqgn", dCB, bc)
        db_diag = torch.einsum("bqsg,bqgn->bsgn", dCB, cc)
        dL = dM * cb_h * L
        ddA_diag = dL.sum(dim=2) - dL.sum(dim=1)

        ddA_q = (ddA_off + ddA_diag - ddA_st_term).permute(0, 2, 1)
        ddA_q[:, :, last_q] = ddA_q[:, :, last_q] + ddA_st_term.sum(dim=1)
        decay_vec = torch.exp(dAc[:, :, last_q])
        if seq_p is not None:
            same = (seq_p[:, c_idx, 0] == seq_p[:, c_idx, last_q]) & carry_mask[:, c_idx, 0]
            decay_vec = decay_vec * same.unsqueeze(-1)
        ddA_q[:, :, last_q] = (
            ddA_q[:, :, last_q] + (dnew_states[:, c_idx] * prev_states[:, c_idx]).sum(dim=(-1, -2)) * decay_vec
        )

        dx_tot = dx_diag + dx_st
        if d_param is not None:
            dx_tot = dx_tot + doc * d_param[None, None, :, None]
        dx_c[:, c_idx] = dx_tot
        ddt_out_c[:, c_idx] = ddt_diag + ddt_st
        ddA_cs_c[:, c_idx] = ddA_q
        db_c[:, c_idx] = db_diag + db_st
        dc_c[:, c_idx] = dc_diag + dc_off

    ddA = torch.flip(torch.cumsum(torch.flip(ddA_cs_c, dims=[-1]), dim=-1), dims=[-1]).permute(0, 1, 3, 2)
    ddt_eff = ddt_out_c + ddA * A.float()[None, None, None, :]
    dA = (ddA * dt_c).sum(dim=(0, 1, 2))

    dx = dx_c.reshape(batch, -1, nheads, headdim)[:, :seqlen]
    dB = db_c.reshape(batch, -1, ngroups, dstate)[:, :seqlen]
    dC = dc_c.reshape(batch, -1, ngroups, dstate)[:, :seqlen]
    ddt_eff = ddt_eff.reshape(batch, -1, nheads)[:, :seqlen]

    dt_pre = dt_raw.float()
    if dt_bias is not None:
        dt_pre = dt_pre + dt_bias.float()
    dt_sp = F.softplus(dt_pre) if dt_softplus else dt_pre
    in_bounds = (dt_sp >= dt_limit[0]) & (dt_sp <= dt_limit[1])
    ddt_sp = ddt_eff * in_bounds
    ddt_pre = ddt_sp * torch.sigmoid(dt_pre) if dt_softplus else ddt_sp
    ddt_bias = ddt_pre.sum(dim=(0, 1)) if dt_bias is not None else None
    dD = (dout.float() * x.float()).sum(dim=(0, 1, 3)) if D is not None else None

    return (
        dx.to(x.dtype),
        ddt_pre.to(dt_raw.dtype),
        dA.to(A.dtype),
        dB.to(B.dtype),
        dC.to(C.dtype),
        None if dD is None else dD.to(D.dtype),
        None if ddt_bias is None else ddt_bias.to(dt_bias.dtype),
        None if dinit is None else dinit.to(init_dtype or x.dtype),
    )


class _Mamba2SSDFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        return_final_states: bool,
    ):
        out, final_state, dt_out, dA_cs, prev_states = _ssd_forward_triton(
            hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit, seq_idx
        )
        ctx.save_for_backward(
            hidden_states,
            dt,
            dt_out,
            dA_cs,
            prev_states,
            A,
            B,
            C,
            D if D is not None else hidden_states.new_empty(0),
            dt_bias if dt_bias is not None else hidden_states.new_empty(0),
            seq_idx if seq_idx is not None else hidden_states.new_empty(0, dtype=torch.int32),
        )
        ctx.has_D = D is not None
        ctx.has_dt_bias = dt_bias is not None
        ctx.has_seq_idx = seq_idx is not None
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.init_dtype = initial_states.dtype if initial_states is not None else hidden_states.dtype
        ctx.return_final_states = return_final_states
        if not return_final_states:
            ctx.mark_non_differentiable(final_state)
        ctx.set_materialize_grads(False)
        return out, final_state

    @staticmethod
    def backward(ctx, dout, dfinal_state):
        x, dt_raw, dt_out, dA_cs, prev_states, A, B, C, D_t, dt_bias_t, seq_t = ctx.saved_tensors
        D = D_t if ctx.has_D else None
        dt_bias = dt_bias_t if ctx.has_dt_bias else None
        seq_idx = seq_t if ctx.has_seq_idx else None
        if dout is None:
            dout = torch.zeros_like(x, dtype=torch.float32)
        bwd_fn = _ssd_backward_triton if x.is_cuda else _ssd_backward_chunked
        grads = bwd_fn(
            dout,
            dfinal_state if ctx.return_final_states else None,
            x,
            dt_raw,
            dt_out,
            dA_cs,
            prev_states,
            A,
            B,
            C,
            D,
            dt_bias,
            ctx.chunk_size,
            ctx.dt_softplus,
            ctx.dt_limit,
            seq_idx,
            ctx.needs_input_grad[7],
            init_dtype=ctx.init_dtype,
        )
        return (*grads, None, None, None, None, None)


@torch.compiler.disable
def triton_mamba2_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    seq_idx: torch.Tensor | None = None,
    return_final_states: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton Mamba-2 SSD chunk scan returning ``(output_fp32, final_state_fp32)``."""
    return _Mamba2SSDFunction.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        chunk_size,
        dt_softplus,
        dt_limit,
        return_final_states,
    )
