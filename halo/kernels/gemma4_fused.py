"""Fused Triton kernels for Gemma-4: Split-D head_dim=512 FlashAttention, router scaled RMSNorm, and PEFT LoRA."""

from __future__ import annotations

import functools
import importlib
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import fused_lora_enabled, gemma4_router_triton_enabled, splitd_flash_attn_enabled
from halo.kernels.fused_lora import fused_lora_forward_op
from halo.kernels.fused_lora import install_fused_peft_lora as _unified_install_fused_peft_lora

_SPLITD_FLASH_ENABLED = splitd_flash_attn_enabled()
_ROUTER_TRITON_ENABLED = gemma4_router_triton_enabled()
_FUSED_LORA_ENABLED = fused_lora_enabled()

_ROUTER_PATCHED_ATTR = "_halo_gemma4_router_patched"
_LORA_PATCHED_ATTR = "_halo_fused_peft_lora"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_LOG2E = 1.4426950408889634
# Cap backward dK/dV GQA-split scratch to 128 MiB so medium sequences saturate all SMs while 32K uses 0 scratch.
_BWD_DKDV_SCRATCH_BUDGET_BYTES = 128 * 1024 * 1024


def split_d_flash_attn_enabled() -> bool:
    return _SPLITD_FLASH_ENABLED


def gemma4_router_triton_enabled() -> bool:
    return _ROUTER_TRITON_ENABLED


@functools.lru_cache(maxsize=16)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.lru_cache(maxsize=1)
def _get_splitd_kernels():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def _splitd_fwd_kernel(
        Q,
        K,
        V,
        Out,
        LSE,
        DOC_ID,
        DOC_START,
        DOC_END,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ob,
        stride_om,
        stride_oh,
        stride_od,
        stride_lb,
        stride_lh,
        stride_lm,
        stride_db,
        stride_dm,
        H_Q,
        S_Q,
        S_KV,
        qk_scale,
        GQA_GROUP: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DOC: tl.constexpr,
        K_EQ_V: tl.constexpr,
        IS_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        INNER_STAGES: tl.constexpr,
        D_SLICE: tl.constexpr,
    ):
        num_m = tl.cdiv(S_Q, BLOCK_M)
        pid_m = (num_m - 1 - tl.program_id(0)) if IS_CAUSAL else tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hkv = hq // GQA_GROUP

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S_Q
        offs_d = tl.arange(0, D_SLICE)
        offs_d128 = tl.arange(0, 128)
        NUM_SLICES: tl.constexpr = 512 // D_SLICE
        prec: tl.constexpr = "ieee" if IS_FP32 else "tf32"

        q_base = Q + b * stride_qb + hq * stride_qh
        k_base = K + b * stride_kb + hkv * stride_kh
        v_base = k_base if K_EQ_V else (V + b * stride_vb + hkv * stride_vh)

        if HAS_DOC:
            doc_q = tl.load(DOC_ID + b * stride_db + offs_m * stride_dm, mask=mask_m, other=-1)
            k_lo_tok = tl.load(DOC_START + b * stride_db + tl.minimum(start_m, S_Q - 1) * stride_dm)
            k_lo = (k_lo_tok // BLOCK_N) * BLOCK_N
            if IS_CAUSAL:
                k_hi = tl.minimum(start_m + BLOCK_M, S_KV)
            else:
                last_q = tl.minimum(start_m + BLOCK_M - 1, S_Q - 1)
                k_hi = tl.minimum(tl.load(DOC_END + b * stride_db + last_q * stride_dm), S_KV)
        else:
            doc_q = tl.zeros((BLOCK_M,), dtype=tl.int32)
            k_lo = 0
            k_hi = tl.minimum(start_m + BLOCK_M, S_KV) if IS_CAUSAL else S_KV

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

        offs_n_base = tl.arange(0, BLOCK_N)
        for start_n in tl.range(k_lo, k_hi, BLOCK_N, num_stages=1):
            offs_n = start_n + offs_n_base
            mask_n = offs_n < S_KV

            qk = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for s in tl.range(0, NUM_SLICES, num_stages=INNER_STAGES):
                d_off = s * D_SLICE + offs_d
                qs = tl.load(
                    q_base + offs_m[:, None] * stride_qm + d_off[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                ks = tl.load(
                    k_base + offs_n[:, None] * stride_kn + d_off[None, :] * stride_kd,
                    mask=mask_n[:, None],
                    other=0.0,
                )
                qk = tl.dot(qs, tl.trans(ks), qk, input_precision=prec)

            if HAS_DOC:
                doc_k = tl.load(DOC_ID + b * stride_db + offs_n * stride_dm, mask=mask_n, other=-2)
                valid = mask_n[None, :] & (doc_q[:, None] == doc_k[None, :])
                if IS_CAUSAL:
                    valid = valid & (offs_n[None, :] <= offs_m[:, None])
                qk = tl.where(valid, qk * qk_scale, float("-inf"))
            elif IS_CAUSAL:
                if (start_n + BLOCK_N > start_m) or (start_n + BLOCK_N > S_KV):
                    valid = mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
                    qk = tl.where(valid, qk * qk_scale, float("-inf"))
                else:
                    qk = qk * qk_scale
            else:
                if start_n + BLOCK_N > S_KV:
                    qk = tl.where(mask_n[None, :], qk * qk_scale, float("-inf"))
                else:
                    qk = qk * qk_scale

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            m_safe = tl.where(m_ij > -1e30, m_ij, 0.0)
            p = tl.math.exp2(qk - m_safe[:, None])
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_safe), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_ij

            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]
            acc2 *= alpha[:, None]
            acc3 *= alpha[:, None]

            p_c = p.to(Q.dtype.element_ty)
            vs = tl.load(
                v_base + offs_n[:, None] * stride_vn + (0 + offs_d128)[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            acc0 = tl.dot(p_c, vs, acc0, input_precision=prec)
            vs = tl.load(
                v_base + offs_n[:, None] * stride_vn + (128 + offs_d128)[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            acc1 = tl.dot(p_c, vs, acc1, input_precision=prec)
            vs = tl.load(
                v_base + offs_n[:, None] * stride_vn + (256 + offs_d128)[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            acc2 = tl.dot(p_c, vs, acc2, input_precision=prec)
            vs = tl.load(
                v_base + offs_n[:, None] * stride_vn + (384 + offs_d128)[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            acc3 = tl.dot(p_c, vs, acc3, input_precision=prec)

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), 0.0)

        o_base = Out + b * stride_ob + hq * stride_oh
        tl.store(
            o_base + offs_m[:, None] * stride_om + (0 + offs_d128)[None, :] * stride_od,
            (acc0 * inv_l[:, None]).to(Q.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(
            o_base + offs_m[:, None] * stride_om + (128 + offs_d128)[None, :] * stride_od,
            (acc1 * inv_l[:, None]).to(Q.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(
            o_base + offs_m[:, None] * stride_om + (256 + offs_d128)[None, :] * stride_od,
            (acc2 * inv_l[:, None]).to(Q.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(
            o_base + offs_m[:, None] * stride_om + (384 + offs_d128)[None, :] * stride_od,
            (acc3 * inv_l[:, None]).to(Q.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(LSE + b * stride_lb + hq * stride_lh + offs_m * stride_lm, lse, mask=mask_m)

    @triton.jit
    def _bwd_delta_kernel(
        Out,
        DO,
        Delta,
        stride_ob,
        stride_om,
        stride_oh,
        stride_od,
        stride_dob,
        stride_dom,
        stride_doh,
        stride_dod,
        stride_delb,
        stride_delh,
        stride_delm,
        H_Q,
        S_Q,
        BLOCK_M: tl.constexpr,
        D_FULL: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S_Q
        offs_d = tl.arange(0, D_FULL)
        o = tl.load(
            Out + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            DO + b * stride_dob + hq * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        tl.store(
            Delta + b * stride_delb + hq * stride_delh + offs_m * stride_delm, tl.sum(o * do, axis=1), mask=mask_m
        )

    @triton.jit
    def _splitd_bwd_dkdv_kernel(
        Q,
        K,
        V,
        DO,
        LSE,
        Delta,
        DK,
        DV,
        DOC_ID,
        DOC_START,
        DOC_END,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_dob,
        stride_dom,
        stride_doh,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_lm,
        stride_dkb,
        stride_dkh,
        stride_dkn,
        stride_dkd,
        stride_dvb,
        stride_dvh,
        stride_dvn,
        stride_dvd,
        stride_db,
        stride_dm,
        H_OUT,
        S_Q,
        S_KV,
        scale,
        qk_scale,
        GQA_LOOP: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DOC: tl.constexpr,
        K_EQ_V: tl.constexpr,
        IS_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        INNER_STAGES: tl.constexpr,
        D_SLICE: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_OUT
        hout = pid_bh % H_OUT
        hkv = (hout * GQA_LOOP) // GQA_GROUP

        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S_KV
        offs_d = tl.arange(0, D_SLICE)
        offs_d128 = tl.arange(0, 128)
        NUM_SLICES: tl.constexpr = 512 // D_SLICE
        prec: tl.constexpr = "ieee" if IS_FP32 else "tf32"

        k_base = K + b * stride_kb + hkv * stride_kh
        v_base = k_base if K_EQ_V else (V + b * stride_vb + hkv * stride_vh)

        if HAS_DOC:
            doc_k = tl.load(DOC_ID + b * stride_db + offs_n * stride_dm, mask=mask_n, other=-2)
            last_k = tl.minimum(start_n + BLOCK_N - 1, S_KV - 1)
            q_hi = tl.minimum(tl.load(DOC_END + b * stride_db + last_k * stride_dm), S_Q)
            if IS_CAUSAL:
                q_lo = start_n
            else:
                q_lo_tok = tl.load(DOC_START + b * stride_db + tl.minimum(start_n, S_KV - 1) * stride_dm)
                q_lo = (q_lo_tok // BLOCK_M) * BLOCK_M
        else:
            doc_k = tl.zeros((BLOCK_N,), dtype=tl.int32)
            q_lo = start_n if IS_CAUSAL else 0
            q_hi = S_Q

        dk0 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dk1 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dk2 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dk3 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dv0 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dv1 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dv2 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dv3 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)

        offs_m_base = tl.arange(0, BLOCK_M)
        for g in range(GQA_LOOP):
            hq = hout * GQA_LOOP + g
            q_base = Q + b * stride_qb + hq * stride_qh
            do_base = DO + b * stride_dob + hq * stride_doh
            lse_base = LSE + b * stride_lb + hq * stride_lh
            del_base = Delta + b * stride_lb + hq * stride_lh

            for start_m in tl.range(q_lo, q_hi, BLOCK_M, num_stages=1):
                offs_m = start_m + offs_m_base
                mask_m = offs_m < S_Q

                qk = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for s in tl.range(0, NUM_SLICES, num_stages=INNER_STAGES):
                    d_off = s * D_SLICE + offs_d
                    qs = tl.load(
                        q_base + offs_m[:, None] * stride_qm + d_off[None, :] * stride_qd,
                        mask=mask_m[:, None],
                        other=0.0,
                    )
                    ks = tl.load(
                        k_base + offs_n[:, None] * stride_kn + d_off[None, :] * stride_kd,
                        mask=mask_n[:, None],
                        other=0.0,
                    )
                    qk = tl.dot(qs, tl.trans(ks), qk, input_precision=prec)
                    dos = tl.load(
                        do_base + offs_m[:, None] * stride_dom + d_off[None, :] * stride_dod,
                        mask=mask_m[:, None],
                        other=0.0,
                    )
                    vs = (
                        ks
                        if K_EQ_V
                        else tl.load(
                            v_base + offs_n[:, None] * stride_vn + d_off[None, :] * stride_vd,
                            mask=mask_n[:, None],
                            other=0.0,
                        )
                    )
                    dp = tl.dot(dos, tl.trans(vs), dp, input_precision=prec)

                lse_m = tl.load(lse_base + offs_m * stride_lm, mask=mask_m, other=0.0)
                del_m = tl.load(del_base + offs_m * stride_lm, mask=mask_m, other=0.0)

                p = tl.math.exp2(qk * qk_scale - lse_m[:, None])
                if HAS_DOC:
                    doc_q = tl.load(DOC_ID + b * stride_db + offs_m * stride_dm, mask=mask_m, other=-1)
                    valid = mask_m[:, None] & mask_n[None, :] & (doc_q[:, None] == doc_k[None, :])
                    if IS_CAUSAL:
                        valid = valid & (offs_n[None, :] <= offs_m[:, None])
                    p = tl.where(valid, p, 0.0)
                elif IS_CAUSAL:
                    if (start_m < start_n + BLOCK_N) or (start_m + BLOCK_M > S_Q) or (start_n + BLOCK_N > S_KV):
                        valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
                        p = tl.where(valid, p, 0.0)
                else:
                    if (start_m + BLOCK_M > S_Q) or (start_n + BLOCK_N > S_KV):
                        valid = mask_m[:, None] & mask_n[None, :]
                        p = tl.where(valid, p, 0.0)

                ds = p * (dp - del_m[:, None])

                p_t = tl.trans(p.to(Q.dtype.element_ty))
                dos = tl.load(
                    do_base + offs_m[:, None] * stride_dom + (0 + offs_d128)[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                dv0 = tl.dot(p_t, dos, dv0, input_precision=prec)
                dos = tl.load(
                    do_base + offs_m[:, None] * stride_dom + (128 + offs_d128)[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                dv1 = tl.dot(p_t, dos, dv1, input_precision=prec)
                dos = tl.load(
                    do_base + offs_m[:, None] * stride_dom + (256 + offs_d128)[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                dv2 = tl.dot(p_t, dos, dv2, input_precision=prec)
                dos = tl.load(
                    do_base + offs_m[:, None] * stride_dom + (384 + offs_d128)[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                dv3 = tl.dot(p_t, dos, dv3, input_precision=prec)

                ds_t = tl.trans(ds.to(Q.dtype.element_ty))
                qs = tl.load(
                    q_base + offs_m[:, None] * stride_qm + (0 + offs_d128)[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                dk0 = tl.dot(ds_t, qs, dk0, input_precision=prec)
                qs = tl.load(
                    q_base + offs_m[:, None] * stride_qm + (128 + offs_d128)[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                dk1 = tl.dot(ds_t, qs, dk1, input_precision=prec)
                qs = tl.load(
                    q_base + offs_m[:, None] * stride_qm + (256 + offs_d128)[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                dk2 = tl.dot(ds_t, qs, dk2, input_precision=prec)
                qs = tl.load(
                    q_base + offs_m[:, None] * stride_qm + (384 + offs_d128)[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                dk3 = tl.dot(ds_t, qs, dk3, input_precision=prec)

        dk_base = DK + b * stride_dkb + hout * stride_dkh
        dv_base = DV + b * stride_dvb + hout * stride_dvh
        tl.store(
            dk_base + offs_n[:, None] * stride_dkn + (0 + offs_d128)[None, :] * stride_dkd,
            (dk0 * scale).to(DK.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dk_base + offs_n[:, None] * stride_dkn + (128 + offs_d128)[None, :] * stride_dkd,
            (dk1 * scale).to(DK.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dk_base + offs_n[:, None] * stride_dkn + (256 + offs_d128)[None, :] * stride_dkd,
            (dk2 * scale).to(DK.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dk_base + offs_n[:, None] * stride_dkn + (384 + offs_d128)[None, :] * stride_dkd,
            (dk3 * scale).to(DK.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvn + (0 + offs_d128)[None, :] * stride_dvd,
            dv0.to(DV.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvn + (128 + offs_d128)[None, :] * stride_dvd,
            dv1.to(DV.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvn + (256 + offs_d128)[None, :] * stride_dvd,
            dv2.to(DV.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvn + (384 + offs_d128)[None, :] * stride_dvd,
            dv3.to(DV.dtype.element_ty),
            mask=mask_n[:, None],
        )

    return triton, _splitd_fwd_kernel, _bwd_delta_kernel, _splitd_bwd_dkdv_kernel


@functools.lru_cache(maxsize=1)
def _get_splitd_dq_kernel():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def _splitd_bwd_dq_kernel(
        Q,
        K,
        V,
        DO,
        LSE,
        Delta,
        DQ,
        DOC_ID,
        DOC_START,
        DOC_END,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_dob,
        stride_dom,
        stride_doh,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_lm,
        stride_dqb,
        stride_dqh,
        stride_dqm,
        stride_dqd,
        stride_db,
        stride_dm,
        H_Q,
        S_Q,
        S_KV,
        scale,
        qk_scale,
        GQA_GROUP: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DOC: tl.constexpr,
        K_EQ_V: tl.constexpr,
        IS_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        INNER_STAGES: tl.constexpr,
        D_SLICE: tl.constexpr,
    ):
        num_m = tl.cdiv(S_Q, BLOCK_M)
        pid_m = (num_m - 1 - tl.program_id(0)) if IS_CAUSAL else tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hkv = hq // GQA_GROUP

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S_Q
        offs_d = tl.arange(0, D_SLICE)
        offs_d128 = tl.arange(0, 128)
        NUM_SLICES: tl.constexpr = 512 // D_SLICE
        prec: tl.constexpr = "ieee" if IS_FP32 else "tf32"

        q_base = Q + b * stride_qb + hq * stride_qh
        do_base = DO + b * stride_dob + hq * stride_doh
        k_base = K + b * stride_kb + hkv * stride_kh
        v_base = k_base if K_EQ_V else (V + b * stride_vb + hkv * stride_vh)

        lse_m = tl.load(LSE + b * stride_lb + hq * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0)
        del_m = tl.load(Delta + b * stride_lb + hq * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0)

        if HAS_DOC:
            doc_q = tl.load(DOC_ID + b * stride_db + offs_m * stride_dm, mask=mask_m, other=-1)
            k_lo_tok = tl.load(DOC_START + b * stride_db + tl.minimum(start_m, S_Q - 1) * stride_dm)
            k_lo = (k_lo_tok // BLOCK_N) * BLOCK_N
            if IS_CAUSAL:
                k_hi = tl.minimum(start_m + BLOCK_M, S_KV)
            else:
                last_q = tl.minimum(start_m + BLOCK_M - 1, S_Q - 1)
                k_hi = tl.minimum(tl.load(DOC_END + b * stride_db + last_q * stride_dm), S_KV)
        else:
            doc_q = tl.zeros((BLOCK_M,), dtype=tl.int32)
            k_lo = 0
            k_hi = tl.minimum(start_m + BLOCK_M, S_KV) if IS_CAUSAL else S_KV

        dq0 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        dq1 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        dq2 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        dq3 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

        offs_n_base = tl.arange(0, BLOCK_N)
        for start_n in tl.range(k_lo, k_hi, BLOCK_N, num_stages=1):
            offs_n = start_n + offs_n_base
            mask_n = offs_n < S_KV

            qk = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for s in tl.range(0, NUM_SLICES, num_stages=INNER_STAGES):
                d_off = s * D_SLICE + offs_d
                qs = tl.load(
                    q_base + offs_m[:, None] * stride_qm + d_off[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                ks = tl.load(
                    k_base + offs_n[:, None] * stride_kn + d_off[None, :] * stride_kd,
                    mask=mask_n[:, None],
                    other=0.0,
                )
                qk = tl.dot(qs, tl.trans(ks), qk, input_precision=prec)
                dos = tl.load(
                    do_base + offs_m[:, None] * stride_dom + d_off[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                vs = (
                    ks
                    if K_EQ_V
                    else tl.load(
                        v_base + offs_n[:, None] * stride_vn + d_off[None, :] * stride_vd,
                        mask=mask_n[:, None],
                        other=0.0,
                    )
                )
                dp = tl.dot(dos, tl.trans(vs), dp, input_precision=prec)

            p = tl.math.exp2(qk * qk_scale - lse_m[:, None])
            if HAS_DOC:
                doc_k = tl.load(DOC_ID + b * stride_db + offs_n * stride_dm, mask=mask_n, other=-2)
                valid = mask_m[:, None] & mask_n[None, :] & (doc_q[:, None] == doc_k[None, :])
                if IS_CAUSAL:
                    valid = valid & (offs_n[None, :] <= offs_m[:, None])
                p = tl.where(valid, p, 0.0)
            elif IS_CAUSAL:
                if (start_n + BLOCK_N > start_m) or (start_m + BLOCK_M > S_Q) or (start_n + BLOCK_N > S_KV):
                    valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
                    p = tl.where(valid, p, 0.0)
            else:
                if (start_m + BLOCK_M > S_Q) or (start_n + BLOCK_N > S_KV):
                    valid = mask_m[:, None] & mask_n[None, :]
                    p = tl.where(valid, p, 0.0)

            ds = (p * (dp - del_m[:, None])).to(Q.dtype.element_ty)

            ks = tl.load(
                k_base + offs_n[:, None] * stride_kn + (0 + offs_d128)[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            dq0 = tl.dot(ds, ks, dq0, input_precision=prec)
            ks = tl.load(
                k_base + offs_n[:, None] * stride_kn + (128 + offs_d128)[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            dq1 = tl.dot(ds, ks, dq1, input_precision=prec)
            ks = tl.load(
                k_base + offs_n[:, None] * stride_kn + (256 + offs_d128)[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            dq2 = tl.dot(ds, ks, dq2, input_precision=prec)
            ks = tl.load(
                k_base + offs_n[:, None] * stride_kn + (384 + offs_d128)[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            dq3 = tl.dot(ds, ks, dq3, input_precision=prec)

        dq_base = DQ + b * stride_dqb + hq * stride_dqh
        tl.store(
            dq_base + offs_m[:, None] * stride_dqm + (0 + offs_d128)[None, :] * stride_dqd,
            (dq0 * scale).to(Q.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(
            dq_base + offs_m[:, None] * stride_dqm + (128 + offs_d128)[None, :] * stride_dqd,
            (dq1 * scale).to(Q.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(
            dq_base + offs_m[:, None] * stride_dqm + (256 + offs_d128)[None, :] * stride_dqd,
            (dq2 * scale).to(Q.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(
            dq_base + offs_m[:, None] * stride_dqm + (384 + offs_d128)[None, :] * stride_dqd,
            (dq3 * scale).to(Q.dtype.element_ty),
            mask=mask_m[:, None],
        )

    return _splitd_bwd_dq_kernel


def doc_bounds_from_position_ids(position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive ``(doc_id, doc_start, doc_end)`` int32 ``[B, S]`` tensors from packed ``position_ids`` with zero syncs."""
    b, seq = position_ids.shape
    is_start = torch.zeros((b, seq), dtype=torch.bool, device=position_ids.device)
    is_start[:, 0] = True
    if seq > 1:
        is_start[:, 1:] = position_ids[:, 1:] <= position_ids[:, :-1]
    doc_id = is_start.to(torch.int32).cumsum(dim=-1) - 1
    pos = torch.arange(seq, device=position_ids.device, dtype=torch.int32).unsqueeze(0).expand(b, seq)
    doc_start = torch.where(is_start, pos, 0).cummax(dim=-1).values
    is_last = torch.zeros_like(is_start)
    is_last[:, -1] = True
    if seq > 1:
        is_last[:, :-1] = is_start[:, 1:]
    doc_end = torch.where(is_last, pos + 1, seq).flip(-1).cummin(dim=-1).values.flip(-1)
    return doc_id.contiguous(), doc_start.contiguous(), doc_end.contiguous()


def _pick_gqa_split(b: int, h_kv: int, gqa: int, s_kv: int, d: int, elem_bytes: int) -> int:
    best = 1
    for s in range(1, gqa + 1):
        if gqa % s == 0 and (s == 1 or 2 * b * h_kv * s * s_kv * d * elem_bytes <= _BWD_DKDV_SCRATCH_BUDGET_BYTES):
            best = s
    return best


class _SplitD512Attention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        causal: bool,
        doc_id: torch.Tensor | None,
        doc_start: torch.Tensor | None,
        doc_end: torch.Tensor | None,
    ) -> torch.Tensor:
        triton, fwd_kernel, _, _ = _get_splitd_kernels()
        b, hq, sq, d = q.shape
        _, hkv, skv, _ = k.shape
        gqa = hq // hkv
        k_eq_v = k.data_ptr() == v.data_ptr() and k.shape == v.shape and k.stride() == v.stride()
        has_doc = doc_id is not None
        is_fp32 = q.dtype == torch.float32

        out = torch.empty((b, sq, hq, d), device=q.device, dtype=q.dtype)
        lse = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)

        if is_fp32:
            bm, bn, nw, ist = 32, 32, 4, 2
        else:
            bm, bn, nw, ist = 32, 64, 4, 3

        d_dummy = q
        fwd_kernel[(triton.cdiv(sq, bm), b * hq)](
            q,
            k,
            v,
            out,
            lse,
            doc_id if has_doc else d_dummy,
            doc_start if has_doc else d_dummy,
            doc_end if has_doc else d_dummy,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            doc_id.stride(0) if has_doc else 0,
            doc_id.stride(1) if has_doc else 0,
            hq,
            sq,
            skv,
            float(scale) * _LOG2E,
            GQA_GROUP=gqa,
            IS_CAUSAL=causal,
            HAS_DOC=has_doc,
            K_EQ_V=k_eq_v,
            IS_FP32=is_fp32,
            BLOCK_M=bm,
            BLOCK_N=bn,
            INNER_STAGES=ist,
            D_SLICE=64,
            num_warps=nw,
            num_stages=1,
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q, k, v, out, lse, doc_id, doc_start, doc_end)
            ctx.scale = float(scale)
            ctx.causal = causal
            ctx.k_eq_v = k_eq_v
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        triton, _, delta_kernel, dkdv_kernel = _get_splitd_kernels()
        dq_kernel = _get_splitd_dq_kernel()
        q, k, v, out, lse, doc_id, doc_start, doc_end = ctx.saved_tensors
        b, hq, sq, d = q.shape
        _, hkv, skv, _ = k.shape
        gqa = hq // hkv
        has_doc = doc_id is not None
        is_fp32 = q.dtype == torch.float32
        do = do.contiguous()

        delta = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)
        delta_kernel[(triton.cdiv(sq, 16), b * hq)](
            out,
            do,
            delta,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            do.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            hq,
            sq,
            BLOCK_M=16,
            D_FULL=d,
            num_warps=4,
        )

        d_dummy = q
        dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
        need_dk = ctx.needs_input_grad[1]
        need_dv = ctx.needs_input_grad[2]
        dk: torch.Tensor | None = None
        dv: torch.Tensor | None = None

        if need_dk or need_dv:
            if is_fp32:
                bm, bn, nw, ist = 32, 16, 4, 2
            else:
                bm, bn, nw, ist = 64, 32, 8, 3
            gqa_split = _pick_gqa_split(b, hkv, gqa, skv, d, k.element_size())
            gqa_loop = gqa // gqa_split
            h_out = hkv * gqa_split
            dk_buf = torch.empty((b, h_out, skv, d), device=k.device, dtype=k.dtype)
            dv_buf = torch.empty((b, h_out, skv, d), device=v.device, dtype=v.dtype)
            dkdv_kernel[(triton.cdiv(skv, bn), b * h_out)](
                q,
                k,
                v,
                do,
                lse,
                delta,
                dk_buf,
                dv_buf,
                doc_id if has_doc else d_dummy,
                doc_start if has_doc else d_dummy,
                doc_end if has_doc else d_dummy,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                do.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                dk_buf.stride(0),
                dk_buf.stride(1),
                dk_buf.stride(2),
                dk_buf.stride(3),
                dv_buf.stride(0),
                dv_buf.stride(1),
                dv_buf.stride(2),
                dv_buf.stride(3),
                doc_id.stride(0) if has_doc else 0,
                doc_id.stride(1) if has_doc else 0,
                h_out,
                sq,
                skv,
                ctx.scale,
                ctx.scale * _LOG2E,
                GQA_LOOP=gqa_loop,
                GQA_GROUP=gqa,
                IS_CAUSAL=ctx.causal,
                HAS_DOC=has_doc,
                K_EQ_V=ctx.k_eq_v,
                IS_FP32=is_fp32,
                BLOCK_M=bm,
                BLOCK_N=bn,
                INNER_STAGES=ist,
                D_SLICE=64,
                num_warps=nw,
                num_stages=1,
            )
            if gqa_split > 1:
                if need_dk:
                    dk = dk_buf.view(b, hkv, gqa_split, skv, d).sum(dim=2, dtype=torch.float32).to(k.dtype)
                if need_dv:
                    dv = dv_buf.view(b, hkv, gqa_split, skv, d).sum(dim=2, dtype=torch.float32).to(v.dtype)
            else:
                dk = dk_buf if need_dk else None
                dv = dv_buf if need_dv else None

        if dq is not None:
            if is_fp32:
                bm, bn, nw, ist = 16, 32, 4, 2
            else:
                bm, bn, nw, ist = 32, 64, 8, 3
            dq_kernel[(triton.cdiv(sq, bm), b * hq)](
                q,
                k,
                v,
                do,
                lse,
                delta,
                dq,
                doc_id if has_doc else d_dummy,
                doc_start if has_doc else d_dummy,
                doc_end if has_doc else d_dummy,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                do.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                dq.stride(3),
                doc_id.stride(0) if has_doc else 0,
                doc_id.stride(1) if has_doc else 0,
                hq,
                sq,
                skv,
                ctx.scale,
                ctx.scale * _LOG2E,
                GQA_GROUP=gqa,
                IS_CAUSAL=ctx.causal,
                HAS_DOC=has_doc,
                K_EQ_V=ctx.k_eq_v,
                IS_FP32=is_fp32,
                BLOCK_M=bm,
                BLOCK_N=bn,
                INNER_STAGES=ist,
                D_SLICE=64,
                num_warps=nw,
                num_stages=1,
            )

        return dq, dk, dv, None, None, None, None, None


def split_d_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    causal: bool = True,
    doc_bounds: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Split-D head_dim=512 Triton FlashAttention returning ``[B, S_q, H_q, 512]``."""
    if doc_bounds is None and position_ids is not None:
        doc_bounds = doc_bounds_from_position_ids(position_ids)
    q = query if query.stride(-1) == 1 else query.contiguous()
    if key is value:
        k = key if key.stride(-1) == 1 else key.contiguous()
        v = k
    else:
        k = key if key.stride(-1) == 1 else key.contiguous()
        v = value if value.stride(-1) == 1 else value.contiguous()
    doc_id, doc_start, doc_end = doc_bounds if doc_bounds is not None else (None, None, None)
    with torch.autocast(q.device.type, enabled=False):
        return _SplitD512Attention.apply(q, k, v, float(scale), bool(causal), doc_id, doc_start, doc_end)


@functools.lru_cache(maxsize=1)
def _get_router_kernels():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def _scaled_rmsnorm_fwd_kernel(
        X,
        Scale,
        Out,
        Rstd,
        stride_x,
        stride_o,
        H,
        eps,
        scalar_root_size,
        ROUND_NORM_BF16: tl.constexpr,
        ROUND_NORM_FP16: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < H
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / H
        rstd = tl.rsqrt(var + eps)
        tl.store(Rstd + row, rstd)
        normed = x * rstd
        if ROUND_NORM_BF16:
            normed = normed.to(tl.bfloat16).to(tl.float32)
        elif ROUND_NORM_FP16:
            normed = normed.to(tl.float16).to(tl.float32)
        s = tl.load(Scale + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(Out + row * stride_o + cols, normed * s * scalar_root_size, mask=mask)

    @triton.jit
    def _scaled_rmsnorm_bwd_kernel(
        DY,
        X,
        Scale,
        Rstd,
        DX,
        DScalePart,
        stride_dy,
        stride_x,
        stride_dx,
        stride_dsp,
        N,
        H,
        rows_per_chunk,
        scalar_root_size,
        NEED_DX: tl.constexpr,
        NEED_DS: tl.constexpr,
        ROUND_NORM_BF16: tl.constexpr,
        ROUND_NORM_FP16: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < H
        s = tl.load(Scale + cols, mask=mask, other=0.0).to(tl.float32)
        w = s * scalar_root_size
        ds_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        r_start = pid * rows_per_chunk
        r_end = tl.minimum(r_start + rows_per_chunk, N)
        for r in range(r_start, r_end):
            dy = tl.load(DY + r * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(X + r * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(Rstd + r)
            normed = x * rstd
            if NEED_DS:
                n_ds = normed
                if ROUND_NORM_BF16:
                    n_ds = normed.to(tl.bfloat16).to(tl.float32)
                elif ROUND_NORM_FP16:
                    n_ds = normed.to(tl.float16).to(tl.float32)
                ds_acc += dy * n_ds * scalar_root_size
            if NEED_DX:
                w_dy = dy * w
                c = tl.sum(w_dy * normed, axis=0) / H
                tl.store(DX + r * stride_dx + cols, (w_dy - normed * c) * rstd, mask=mask)

        if NEED_DS:
            tl.store(DScalePart + pid * stride_dsp + cols, ds_acc, mask=mask)

    return triton, _scaled_rmsnorm_fwd_kernel, _scaled_rmsnorm_bwd_kernel


class _FusedRouterScaledRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor,
        scalar_root_size: float,
        eps: float,
    ) -> torch.Tensor:
        triton, fwd_kernel, _ = _get_router_kernels()
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        n_rows, hidden = x2d.shape
        out_dtype = x.dtype if x.dtype == scale.dtype else torch.promote_types(x.dtype, scale.dtype)
        out = torch.empty((n_rows, hidden), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_h = 1 << (max(1, hidden) - 1).bit_length()
        nw = 4 if block_h <= 1024 else (8 if block_h <= 4096 else 16)
        fwd_kernel[(n_rows,)](
            x2d,
            scale,
            out,
            rstd,
            x2d.stride(0),
            out.stride(0),
            hidden,
            float(eps),
            float(scalar_root_size),
            ROUND_NORM_BF16=(x.dtype == torch.bfloat16),
            ROUND_NORM_FP16=(x.dtype == torch.float16),
            BLOCK_H=block_h,
            num_warps=nw,
        )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x2d, scale, rstd)
            ctx.scalar_root_size = float(scalar_root_size)
            ctx.orig_shape = orig_shape
            ctx.x_dtype = x.dtype
            ctx.block_h = block_h
            ctx.nw = nw
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        _, _, bwd_kernel = _get_router_kernels()
        x2d, scale, rstd = ctx.saved_tensors
        n_rows, hidden = x2d.shape
        dy2d = dy.reshape(-1, hidden).contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_ds = ctx.needs_input_grad[1]
        dx = torch.empty_like(x2d) if need_dx else x2d
        sm = _sm_count(x2d.device.index)
        chunks = min(n_rows, max(1, sm * 4)) if need_ds else min(n_rows, max(1, sm * 8))
        rows_per_chunk = (n_rows + chunks - 1) // chunks
        n_chunks = (n_rows + rows_per_chunk - 1) // rows_per_chunk
        dsp = torch.empty((n_chunks, hidden), device=x2d.device, dtype=torch.float32) if need_ds else x2d
        bwd_kernel[(n_chunks,)](
            dy2d,
            x2d,
            scale,
            rstd,
            dx,
            dsp,
            dy2d.stride(0),
            x2d.stride(0),
            dx.stride(0),
            dsp.stride(0) if need_ds else 0,
            n_rows,
            hidden,
            rows_per_chunk,
            ctx.scalar_root_size,
            NEED_DX=need_dx,
            NEED_DS=need_ds,
            ROUND_NORM_BF16=(ctx.x_dtype == torch.bfloat16),
            ROUND_NORM_FP16=(ctx.x_dtype == torch.float16),
            BLOCK_H=ctx.block_h,
            num_warps=ctx.nw,
        )
        dscale = dsp.sum(dim=0).to(scale.dtype) if need_ds else None
        return (dx.view(ctx.orig_shape) if need_dx else None), dscale, None, None


def fused_gemma4_router_scaled_rmsnorm(
    hidden_states: torch.Tensor,
    scale: torch.Tensor,
    scalar_root_size: float,
    eps: float,
) -> torch.Tensor:
    """Single-pass Triton weightless RMSNorm + scale * scalar_root_size with deterministic chunked backward."""
    if torch.is_autocast_enabled("cuda"):
        with torch.autocast("cuda", enabled=False):
            return _FusedRouterScaledRMSNorm.apply(hidden_states, scale, float(scalar_root_size), float(eps))
    return _FusedRouterScaledRMSNorm.apply(hidden_states, scale, float(scalar_root_size), float(eps))


def _can_use_fused_router(router: nn.Module, hidden_states: torch.Tensor) -> bool:
    if not (_ROUTER_TRITON_ENABLED and hidden_states.is_cuda and hidden_states.numel() > 0):
        return False
    if type(hidden_states) is not torch.Tensor or hidden_states.dtype not in _SUPPORTED_DTYPES:
        return False
    if hidden_states.shape[-1] > 16384:
        return False
    norm = getattr(router, "norm", None)
    scale = getattr(router, "scale", None)
    if norm is None or scale is None or getattr(norm, "with_scale", False):
        return False
    if norm._forward_hooks or norm._forward_pre_hooks:
        return False
    if getattr(scale, "_local_tensor", None) is not None or scale.dtype not in _SUPPORTED_DTYPES:
        return False
    return scale.device == hidden_states.device and scale.shape == (hidden_states.shape[-1],)


def patch_gemma4_router(modeling_module: Any) -> bool:
    """Fuse ``Gemma4TextRouter`` norm+scale prologue in place while keeping ``self.proj`` and top-k exact. Idempotent."""
    if not _ROUTER_TRITON_ENABLED:
        return False
    router_cls = getattr(modeling_module, "Gemma4TextRouter", None)
    if router_cls is None or getattr(router_cls.forward, _ROUTER_PATCHED_ATTR, False):
        return False
    orig_forward = router_cls.forward

    @functools.wraps(orig_forward)
    def fused_router_forward(self, hidden_states: torch.Tensor):
        if not _can_use_fused_router(self, hidden_states):
            return orig_forward(self, hidden_states)
        normed = fused_gemma4_router_scaled_rmsnorm(
            hidden_states,
            self.scale,
            self.scalar_root_size,
            self.eps,
        )
        expert_scores = self.proj(normed)
        router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(
            router_probabilities,
            k=self.config.top_k_experts,
            dim=-1,
        )
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
        return router_probabilities, top_k_weights, top_k_index

    setattr(fused_router_forward, _ROUTER_PATCHED_ATTR, True)
    router_cls.forward = fused_router_forward
    return True


def _is_plain_linear(module: nn.Module | None) -> bool:
    if not isinstance(module, nn.Linear):
        return False
    if getattr(module, "active_adapters", None) is not None or hasattr(module, "base_layer"):
        return False
    if getattr(module.weight, "_local_tensor", None) is not None:
        return False
    cls = type(module)
    if cls.forward is nn.Linear.forward:
        return True
    is_fsdp = any(
        base.__name__ == "FSDPModule" or getattr(base, "__module__", "").startswith("torch.distributed.fsdp")
        for base in cls.__mro__
    )
    if not is_fsdp:
        return False
    for base in cls.__mro__[1:]:
        if base.__name__ == "FSDPModule" or getattr(base, "__module__", "").startswith("torch.distributed.fsdp"):
            continue
        return base.forward is nn.Linear.forward
    return False


class _FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.stride(0) != 1 and x2d.stride(1) != 1:
            x2d = x2d.contiguous()
        out, mid = fused_lora_forward_op(x2d, base_weight, base_bias, lora_a, lora_b, float(scaling))
        ctx.save_for_backward(x2d, base_weight, lora_a, lora_b, mid)
        ctx.scaling = scaling
        ctx.has_bias = base_bias is not None
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, base_weight, lora_a, lora_b, mid = ctx.saved_tensors
        scaling = ctx.scaling
        go2d = grad_out.reshape(-1, grad_out.shape[-1])
        if go2d.stride(0) != 1 and go2d.stride(1) != 1:
            go2d = go2d.contiguous()

        need_x, need_bw, need_bb, need_a, need_b, _ = ctx.needs_input_grad

        d_mid = torch.mm(go2d, lora_b) if (need_x or need_a) else None
        if d_mid is not None:
            d_mid.mul_(scaling)

        dx = None
        if need_x:
            dx = torch.mm(go2d, base_weight)
            dx.addmm_(d_mid, lora_a, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.orig_shape)

        dbw = torch.mm(go2d.t(), x2d) if need_bw else None
        dbb = go2d.sum(dim=0) if (ctx.has_bias and need_bb) else None
        da = torch.mm(d_mid.t(), x2d) if need_a else None
        if need_b:
            db = torch.empty((lora_b.shape[0], lora_b.shape[1]), device=go2d.device, dtype=lora_b.dtype)
            torch.addmm(db, go2d.t(), mid, beta=0.0, alpha=scaling, out=db)
        else:
            db = None
        return dx, dbw, dbb, da, db, None


def _resolve_vanilla_lora_tensors(layer, x: torch.Tensor):
    if not (_FUSED_LORA_ENABLED and x.is_cuda and x.numel() > 0):
        return None
    if layer.disable_adapters or layer.merged:
        return None
    active = layer.active_adapters
    if len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in layer.lora_A or adapter not in layer.lora_B:
        return None
    if adapter in getattr(layer, "lora_variant", ()):
        return None
    dropout = layer.lora_dropout[adapter]
    if not (
        isinstance(dropout, nn.Identity)
        or (isinstance(dropout, nn.Dropout) and (dropout.p == 0.0 or not layer.training))
    ):
        return None
    scaling = layer.scaling[adapter]
    if not isinstance(scaling, (int, float)):
        return None
    base = layer.base_layer
    if not _is_plain_linear(base) or base._forward_hooks or base._forward_pre_hooks:
        return None
    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    if not (isinstance(lora_a, nn.Linear) and isinstance(lora_b, nn.Linear)):
        return None
    if lora_a._forward_hooks or lora_a._forward_pre_hooks or lora_b._forward_hooks or lora_b._forward_pre_hooks:
        return None
    if lora_a.bias is not None or lora_b.bias is not None or lora_a.weight.shape[0] <= 0:
        return None
    if (
        getattr(lora_a.weight, "_local_tensor", None) is not None
        or getattr(lora_b.weight, "_local_tensor", None) is not None
    ):
        return None
    compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
    if not (x.dtype == base.weight.dtype == lora_a.weight.dtype == lora_b.weight.dtype == compute_dtype):
        return None
    if base.bias is not None and base.bias.dtype != compute_dtype:
        return None
    return base.weight, base.bias, lora_a.weight, lora_b.weight, float(scaling)


def install_fused_peft_lora() -> None:
    """Delegate to the unified SAC-safe, registry-tracked PEFT LoRA wrapper."""
    _unified_install_fused_peft_lora()
