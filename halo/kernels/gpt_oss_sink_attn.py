"""Deterministic Triton FlashAttention-with-Sinks and fused PEFT LoRA for GPT-OSS."""

from __future__ import annotations

import functools
import importlib
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import fused_lora_enabled, gptoss_sink_flash_enabled
from halo.kernels.fused_lora import fused_lora_forward_op
from halo.kernels.fused_lora import install_fused_peft_lora as _unified_install_fused_peft_lora

GPT_OSS_SINK_FLASH = "gpt_oss_triton_sinks"

_SINK_FLASH_ENABLED = gptoss_sink_flash_enabled()
_FUSED_LORA_ENABLED = fused_lora_enabled()

_LORA_PATCHED_ATTR = "_halo_fused_peft_lora"
_DOC_BOUNDS_MEMO_ATTR = "_halo_gptoss_doc_bounds"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128)

_LOG2E = 1.4426950408889634
# Cap backward dK/dV GQA-split scratch to 64 MiB so short sequences saturate SMs while long sequences use 0 scratch.
_BWD_DKDV_SCRATCH_BUDGET_BYTES = 64 * 1024 * 1024


def gpt_oss_sink_flash_enabled() -> bool:
    return _SINK_FLASH_ENABLED


@functools.lru_cache(maxsize=16)
def _device_arch(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return int(props.major), int(props.multi_processor_count)


@functools.lru_cache(maxsize=1)
def _get_sink_attn_kernels():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def _sink_attn_fwd_kernel(
        Q,
        K,
        V,
        SINKS,
        Out,
        LSE,
        DOC_ID,
        DOC_START,
        PAD_MASK,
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
        stride_pb,
        stride_pm,
        H_Q,
        S_Q,
        S_KV,
        qk_scale,
        window_size,
        HEAD_DIM: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HAS_SINKS: tl.constexpr,
        HAS_SLIDING: tl.constexpr,
        HAS_DOC: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        IS_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        num_m = tl.cdiv(S_Q, BLOCK_M)
        pid_m = num_m - 1 - tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hkv = hq // GQA_GROUP

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S_Q
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n_base = tl.arange(0, BLOCK_N)
        prec: tl.constexpr = "ieee" if IS_FP32 else "tf32"

        q_base = Q + b * stride_qb + hq * stride_qh
        k_base = K + b * stride_kb + hkv * stride_kh
        v_base = V + b * stride_vb + hkv * stride_vh

        q = tl.load(
            q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )

        k_hi = tl.minimum(start_m + BLOCK_M, S_KV)
        k_lo_raw = 0
        if HAS_SLIDING:
            k_lo_raw = tl.maximum(k_lo_raw, start_m - window_size + 1)

        if HAS_DOC:
            doc_row = DOC_ID + b * stride_db
            doc_q = tl.load(doc_row + offs_m * stride_dm, mask=mask_m, other=-1)
            first_m = tl.minimum(start_m, S_Q - 1)
            last_m = tl.minimum(start_m + BLOCK_M - 1, S_Q - 1)
            doc_q_lo = tl.load(doc_row + first_m * stride_dm)
            doc_q_hi = tl.load(doc_row + last_m * stride_dm)
            doc_k_lo = tl.load(DOC_START + b * stride_db + first_m * stride_dm)
            k_lo_raw = tl.maximum(k_lo_raw, doc_k_lo)
        else:
            doc_row = DOC_ID
            doc_q = tl.zeros((BLOCK_M,), dtype=tl.int32)
            doc_q_lo = 0
            doc_q_hi = 0
            doc_k_lo = 0

        k_lo = (k_lo_raw // BLOCK_N) * BLOCK_N

        if HAS_PAD_MASK:
            k_full_lo = k_hi
            k_full_hi = k_hi
        else:
            full_lo_raw = 0
            if HAS_SLIDING:
                full_lo_raw = tl.maximum(full_lo_raw, start_m + BLOCK_M - window_size)
            if HAS_DOC:
                full_lo_raw = tl.maximum(full_lo_raw, doc_k_lo)
            k_full_lo = tl.cdiv(full_lo_raw, BLOCK_N) * BLOCK_N
            k_full_hi = (tl.minimum(start_m, S_KV) // BLOCK_N) * BLOCK_N
            if HAS_DOC:
                same_doc = doc_q_lo == doc_q_hi
                k_full_lo = tl.where(same_doc, k_full_lo, k_hi)
            k_full_lo = tl.maximum(k_lo, tl.minimum(k_full_lo, k_hi))
            k_full_hi = tl.maximum(k_full_lo, tl.minimum(k_full_hi, k_hi))

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        # Left boundary tiles (window or unaligned document start).
        for start_n in range(k_lo, k_full_lo, BLOCK_N):
            offs_n = start_n + offs_n_base
            mask_n = offs_n < S_KV
            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=prec) * qk_scale
            valid = mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
            if HAS_SLIDING:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < window_size)
            if HAS_DOC:
                doc_k = tl.load(doc_row + offs_n * stride_dm, mask=mask_n, other=-2)
                valid = valid & (doc_q[:, None] == doc_k[None, :])
            if HAS_PAD_MASK:
                pad_k = tl.load(PAD_MASK + b * stride_pb + offs_n * stride_pm, mask=mask_n, other=0) != 0
                valid = valid & pad_k[None, :]
            qk = tl.where(valid, qk, float("-inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == m_new, 1.0, tl.math.exp2(m_i - m_new))
            p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - m_new[:, None]))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(V.dtype.element_ty), v, acc, input_precision=prec)
            m_i = m_new

        # Unmasked interior tiles.
        for start_n in range(k_full_lo, k_full_hi, BLOCK_N):
            offs_n = start_n + offs_n_base
            k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd)
            qk = tl.dot(q, tl.trans(k), input_precision=prec) * qk_scale
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == m_new, 1.0, tl.math.exp2(m_i - m_new))
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd)
            acc = tl.dot(p.to(V.dtype.element_ty), v, acc, input_precision=prec)
            m_i = m_new

        # Diagonal and right boundary tiles.
        for start_n in range(k_full_hi, k_hi, BLOCK_N):
            offs_n = start_n + offs_n_base
            mask_n = offs_n < S_KV
            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=prec) * qk_scale
            valid = mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
            if HAS_SLIDING:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < window_size)
            if HAS_DOC:
                doc_k = tl.load(doc_row + offs_n * stride_dm, mask=mask_n, other=-2)
                valid = valid & (doc_q[:, None] == doc_k[None, :])
            if HAS_PAD_MASK:
                pad_k = tl.load(PAD_MASK + b * stride_pb + offs_n * stride_pm, mask=mask_n, other=0) != 0
                valid = valid & pad_k[None, :]
            qk = tl.where(valid, qk, float("-inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == m_new, 1.0, tl.math.exp2(m_i - m_new))
            p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - m_new[:, None]))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(V.dtype.element_ty), v, acc, input_precision=prec)
            m_i = m_new

        if HAS_SINKS:
            sink_h = tl.load(SINKS + hq).to(tl.float32)
            sink_2 = tl.where(sink_h > -1.0e30, sink_h * 1.4426950408889634, float("-inf"))
            m_tot = tl.maximum(m_i, sink_2)
            alpha_kv = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_tot))
            alpha_sink = tl.where(sink_2 == float("-inf"), 0.0, tl.math.exp2(sink_2 - m_tot))
            l_tot = l_i * alpha_kv + alpha_sink
            inv_l = tl.where(l_tot > 0.0, alpha_kv / l_tot, 0.0)
            lse_2 = tl.where(l_tot > 0.0, m_tot + tl.math.log2(l_tot), float("-inf"))
        else:
            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            lse_2 = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))

        out = (acc * inv_l[:, None]).to(Out.dtype.element_ty)
        tl.store(
            Out + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
            out,
            mask=mask_m[:, None],
        )
        tl.store(LSE + b * stride_lb + hq * stride_lh + offs_m * stride_lm, lse_2, mask=mask_m)

    @triton.jit
    def _sink_attn_bwd_delta_kernel(
        Out,
        DO,
        LSE,
        SINKS,
        Delta,
        DSinkPartial,
        stride_ob,
        stride_om,
        stride_oh,
        stride_od,
        stride_dob,
        stride_dom,
        stride_doh,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_lm,
        stride_delb,
        stride_delh,
        stride_delm,
        stride_dsb,
        stride_dsh,
        stride_dsm,
        H_Q,
        S_Q,
        HEAD_DIM: tl.constexpr,
        COMPUTE_DSINK: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S_Q
        offs_d = tl.arange(0, HEAD_DIM)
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
        delta = tl.sum(o * do, axis=1)
        tl.store(Delta + b * stride_delb + hq * stride_delh + offs_m * stride_delm, delta, mask=mask_m)
        if COMPUTE_DSINK:
            sink_h = tl.load(SINKS + hq).to(tl.float32)
            sink_2 = tl.where(sink_h > -1.0e30, sink_h * 1.4426950408889634, float("-inf"))
            lse_2 = tl.load(
                LSE + b * stride_lb + hq * stride_lh + offs_m * stride_lm, mask=mask_m, other=float("-inf")
            )
            p_sink = tl.where(
                mask_m & (sink_2 != float("-inf")) & (lse_2 != float("-inf")),
                tl.math.exp2(sink_2 - lse_2),
                0.0,
            )
            dsink_blk = -tl.sum(p_sink * delta, axis=0)
            tl.store(DSinkPartial + b * stride_dsb + hq * stride_dsh + pid_m * stride_dsm, dsink_blk)

    @triton.jit
    def _sink_attn_bwd_dkdv_kernel(
        Q,
        K,
        V,
        DO,
        LSE,
        Delta,
        DK,
        DV,
        DOC_ID,
        DOC_END,
        PAD_MASK,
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
        stride_pb,
        stride_pm,
        H_OUT,
        S_Q,
        S_KV,
        scale,
        qk_scale,
        window_size,
        HEAD_DIM: tl.constexpr,
        GQA_LOOP: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HAS_SLIDING: tl.constexpr,
        HAS_DOC: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        IS_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_OUT
        hout = pid_bh % H_OUT
        hkv = (hout * GQA_LOOP) // GQA_GROUP

        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S_KV
        offs_d = tl.arange(0, HEAD_DIM)
        offs_m_base = tl.arange(0, BLOCK_M)
        prec: tl.constexpr = "ieee" if IS_FP32 else "tf32"

        k_base = K + b * stride_kb + hkv * stride_kh
        v_base = V + b * stride_vb + hkv * stride_vh
        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=mask_n[:, None],
            other=0.0,
        )
        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=mask_n[:, None],
            other=0.0,
        )
        k_t = tl.trans(k)
        v_t = tl.trans(v)

        q_lo = (start_n // BLOCK_M) * BLOCK_M
        q_hi = S_Q
        if HAS_SLIDING:
            q_hi = tl.minimum(q_hi, start_n + BLOCK_N - 1 + window_size)

        if HAS_DOC:
            doc_row = DOC_ID + b * stride_db
            doc_k = tl.load(doc_row + offs_n * stride_dm, mask=mask_n, other=-2)
            first_n = tl.minimum(start_n, S_KV - 1)
            last_n = tl.minimum(start_n + BLOCK_N - 1, S_KV - 1)
            doc_k_lo = tl.load(doc_row + first_n * stride_dm)
            doc_k_hi = tl.load(doc_row + last_n * stride_dm)
            doc_q_hi = tl.load(DOC_END + b * stride_db + last_n * stride_dm)
            q_hi = tl.minimum(q_hi, doc_q_hi)
        else:
            doc_row = DOC_ID
            doc_k = tl.zeros((BLOCK_N,), dtype=tl.int32)
            doc_k_lo = 0
            doc_k_hi = 0
            doc_q_hi = S_Q

        if HAS_PAD_MASK:
            pad_k = tl.load(PAD_MASK + b * stride_pb + offs_n * stride_pm, mask=mask_n, other=0) != 0
            q_full_lo = q_hi
            q_full_hi = q_hi
        else:
            pad_k = tl.full((BLOCK_N,), 1, dtype=tl.int1)
            q_full_lo = tl.cdiv(start_n + BLOCK_N, BLOCK_M) * BLOCK_M
            full_hi_raw = S_Q
            if HAS_SLIDING:
                full_hi_raw = tl.minimum(full_hi_raw, start_n + window_size)
            if HAS_DOC:
                full_hi_raw = tl.minimum(full_hi_raw, doc_q_hi)
            q_full_hi = (full_hi_raw // BLOCK_M) * BLOCK_M
            all_k_valid = start_n + BLOCK_N <= S_KV
            if HAS_DOC:
                all_k_valid = all_k_valid & (doc_k_lo == doc_k_hi)
            q_full_lo = tl.where(all_k_valid, q_full_lo, q_hi)
            q_full_lo = tl.maximum(q_lo, tl.minimum(q_full_lo, q_hi))
            q_full_hi = tl.maximum(q_full_lo, tl.minimum(q_full_hi, q_hi))

        dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

        for g in range(GQA_LOOP):
            hq = hout * GQA_LOOP + g
            q_base = Q + b * stride_qb + hq * stride_qh
            do_base = DO + b * stride_dob + hq * stride_doh
            lse_base = LSE + b * stride_lb + hq * stride_lh
            del_base = Delta + b * stride_lb + hq * stride_lh

            # Diagonal and left boundary tiles.
            for start_m in range(q_lo, q_full_lo, BLOCK_M):
                offs_m = start_m + offs_m_base
                mask_m = offs_m < S_Q
                q = tl.load(
                    q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                do = tl.load(
                    do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                lse_m = tl.load(lse_base + offs_m * stride_lm, mask=mask_m, other=0.0)
                del_m = tl.load(del_base + offs_m * stride_lm, mask=mask_m, other=0.0)
                qk = tl.dot(q, k_t, input_precision=prec) * qk_scale
                valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
                if HAS_SLIDING:
                    valid = valid & ((offs_m[:, None] - offs_n[None, :]) < window_size)
                if HAS_DOC:
                    doc_q = tl.load(doc_row + offs_m * stride_dm, mask=mask_m, other=-1)
                    valid = valid & (doc_q[:, None] == doc_k[None, :])
                if HAS_PAD_MASK:
                    valid = valid & pad_k[None, :]
                p = tl.where(valid, tl.math.exp2(qk - lse_m[:, None]), 0.0)
                dp = tl.dot(do, v_t, input_precision=prec)
                ds = p * (dp - del_m[:, None])
                dv = tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do, dv, input_precision=prec)
                dk = tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, dk, input_precision=prec)

            # Unmasked interior tiles.
            for start_m in range(q_full_lo, q_full_hi, BLOCK_M):
                offs_m = start_m + offs_m_base
                q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd)
                do = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod)
                lse_m = tl.load(lse_base + offs_m * stride_lm)
                del_m = tl.load(del_base + offs_m * stride_lm)
                qk = tl.dot(q, k_t, input_precision=prec) * qk_scale
                p = tl.math.exp2(qk - lse_m[:, None])
                dp = tl.dot(do, v_t, input_precision=prec)
                ds = p * (dp - del_m[:, None])
                dv = tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do, dv, input_precision=prec)
                dk = tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, dk, input_precision=prec)

            # Right boundary tiles (window edge, doc end, or sequence tail).
            for start_m in range(q_full_hi, q_hi, BLOCK_M):
                offs_m = start_m + offs_m_base
                mask_m = offs_m < S_Q
                q = tl.load(
                    q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                do = tl.load(
                    do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                lse_m = tl.load(lse_base + offs_m * stride_lm, mask=mask_m, other=0.0)
                del_m = tl.load(del_base + offs_m * stride_lm, mask=mask_m, other=0.0)
                qk = tl.dot(q, k_t, input_precision=prec) * qk_scale
                valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
                if HAS_SLIDING:
                    valid = valid & ((offs_m[:, None] - offs_n[None, :]) < window_size)
                if HAS_DOC:
                    doc_q = tl.load(doc_row + offs_m * stride_dm, mask=mask_m, other=-1)
                    valid = valid & (doc_q[:, None] == doc_k[None, :])
                if HAS_PAD_MASK:
                    valid = valid & pad_k[None, :]
                p = tl.where(valid, tl.math.exp2(qk - lse_m[:, None]), 0.0)
                dp = tl.dot(do, v_t, input_precision=prec)
                ds = p * (dp - del_m[:, None])
                dv = tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do, dv, input_precision=prec)
                dk = tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, dk, input_precision=prec)

        dk_base = DK + b * stride_dkb + hout * stride_dkh
        dv_base = DV + b * stride_dvb + hout * stride_dvh
        tl.store(
            dk_base + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
            (dk * scale).to(DK.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
            dv.to(DV.dtype.element_ty),
            mask=mask_n[:, None],
        )

    return triton, _sink_attn_fwd_kernel, _sink_attn_bwd_delta_kernel, _sink_attn_bwd_dkdv_kernel


@functools.lru_cache(maxsize=1)
def _get_sink_attn_dq_kernel():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def _sink_attn_bwd_dq_kernel(
        Q,
        K,
        V,
        DO,
        LSE,
        Delta,
        DQ,
        DOC_ID,
        DOC_START,
        PAD_MASK,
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
        stride_pb,
        stride_pm,
        H_Q,
        S_Q,
        S_KV,
        scale,
        qk_scale,
        window_size,
        HEAD_DIM: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HAS_SLIDING: tl.constexpr,
        HAS_DOC: tl.constexpr,
        HAS_PAD_MASK: tl.constexpr,
        IS_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        num_m = tl.cdiv(S_Q, BLOCK_M)
        pid_m = num_m - 1 - tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hkv = hq // GQA_GROUP

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S_Q
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n_base = tl.arange(0, BLOCK_N)
        prec: tl.constexpr = "ieee" if IS_FP32 else "tf32"

        q_base = Q + b * stride_qb + hq * stride_qh
        do_base = DO + b * stride_dob + hq * stride_doh
        k_base = K + b * stride_kb + hkv * stride_kh
        v_base = V + b * stride_vb + hkv * stride_vh

        q = tl.load(
            q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )
        do = tl.load(
            do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
            mask=mask_m[:, None],
            other=0.0,
        )
        lse_m = tl.load(LSE + b * stride_lb + hq * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0)
        del_m = tl.load(Delta + b * stride_lb + hq * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0)

        k_hi = tl.minimum(start_m + BLOCK_M, S_KV)
        k_lo_raw = 0
        if HAS_SLIDING:
            k_lo_raw = tl.maximum(k_lo_raw, start_m - window_size + 1)

        if HAS_DOC:
            doc_row = DOC_ID + b * stride_db
            doc_q = tl.load(doc_row + offs_m * stride_dm, mask=mask_m, other=-1)
            first_m = tl.minimum(start_m, S_Q - 1)
            last_m = tl.minimum(start_m + BLOCK_M - 1, S_Q - 1)
            doc_q_lo = tl.load(doc_row + first_m * stride_dm)
            doc_q_hi = tl.load(doc_row + last_m * stride_dm)
            doc_k_lo = tl.load(DOC_START + b * stride_db + first_m * stride_dm)
            k_lo_raw = tl.maximum(k_lo_raw, doc_k_lo)
        else:
            doc_row = DOC_ID
            doc_q = tl.zeros((BLOCK_M,), dtype=tl.int32)
            doc_q_lo = 0
            doc_q_hi = 0
            doc_k_lo = 0

        k_lo = (k_lo_raw // BLOCK_N) * BLOCK_N

        if HAS_PAD_MASK:
            k_full_lo = k_hi
            k_full_hi = k_hi
        else:
            full_lo_raw = 0
            if HAS_SLIDING:
                full_lo_raw = tl.maximum(full_lo_raw, start_m + BLOCK_M - window_size)
            if HAS_DOC:
                full_lo_raw = tl.maximum(full_lo_raw, doc_k_lo)
            k_full_lo = tl.cdiv(full_lo_raw, BLOCK_N) * BLOCK_N
            k_full_hi = (tl.minimum(start_m, S_KV) // BLOCK_N) * BLOCK_N
            if HAS_DOC:
                same_doc = doc_q_lo == doc_q_hi
                k_full_lo = tl.where(same_doc, k_full_lo, k_hi)
            k_full_lo = tl.maximum(k_lo, tl.minimum(k_full_lo, k_hi))
            k_full_hi = tl.maximum(k_full_lo, tl.minimum(k_full_hi, k_hi))

        dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        for start_n in range(k_lo, k_full_lo, BLOCK_N):
            offs_n = start_n + offs_n_base
            mask_n = offs_n < S_KV
            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=prec) * qk_scale
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
            if HAS_SLIDING:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < window_size)
            if HAS_DOC:
                doc_k = tl.load(doc_row + offs_n * stride_dm, mask=mask_n, other=-2)
                valid = valid & (doc_q[:, None] == doc_k[None, :])
            if HAS_PAD_MASK:
                pad_k = tl.load(PAD_MASK + b * stride_pb + offs_n * stride_pm, mask=mask_n, other=0) != 0
                valid = valid & pad_k[None, :]
            p = tl.where(valid, tl.math.exp2(qk - lse_m[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=prec)
            ds = (p * (dp - del_m[:, None])).to(Q.dtype.element_ty)
            dq = tl.dot(ds, k, dq, input_precision=prec)

        for start_n in range(k_full_lo, k_full_hi, BLOCK_N):
            offs_n = start_n + offs_n_base
            k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd)
            v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd)
            qk = tl.dot(q, tl.trans(k), input_precision=prec) * qk_scale
            p = tl.math.exp2(qk - lse_m[:, None])
            dp = tl.dot(do, tl.trans(v), input_precision=prec)
            ds = (p * (dp - del_m[:, None])).to(Q.dtype.element_ty)
            dq = tl.dot(ds, k, dq, input_precision=prec)

        for start_n in range(k_full_hi, k_hi, BLOCK_N):
            offs_n = start_n + offs_n_base
            mask_n = offs_n < S_KV
            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), input_precision=prec) * qk_scale
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
            if HAS_SLIDING:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < window_size)
            if HAS_DOC:
                doc_k = tl.load(doc_row + offs_n * stride_dm, mask=mask_n, other=-2)
                valid = valid & (doc_q[:, None] == doc_k[None, :])
            if HAS_PAD_MASK:
                pad_k = tl.load(PAD_MASK + b * stride_pb + offs_n * stride_pm, mask=mask_n, other=0) != 0
                valid = valid & pad_k[None, :]
            p = tl.where(valid, tl.math.exp2(qk - lse_m[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=prec)
            ds = (p * (dp - del_m[:, None])).to(Q.dtype.element_ty)
            dq = tl.dot(ds, k, dq, input_precision=prec)

        dq_base = DQ + b * stride_dqb + hq * stride_dqh
        tl.store(
            dq_base + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
            (dq * scale).to(DQ.dtype.element_ty),
            mask=mask_m[:, None],
        )

    return _sink_attn_bwd_dq_kernel


def doc_bounds_from_position_ids(position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive ``(doc_id, doc_start, doc_end)`` int32 tensors from packed ``position_ids`` with zero host syncs."""
    if not position_ids.is_inference():
        memo = getattr(position_ids, _DOC_BOUNDS_MEMO_ATTR, None)
        if memo is not None and memo[0] == position_ids._version:
            return memo[1]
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
    bounds = (doc_id.contiguous(), doc_start.contiguous(), doc_end.contiguous())
    if not position_ids.is_inference():
        setattr(position_ids, _DOC_BOUNDS_MEMO_ATTR, (position_ids._version, bounds))
    return bounds


def _pick_gqa_split(
    b: int,
    h_kv: int,
    gqa: int,
    s_kv: int,
    d: int,
    bn: int,
    elem_bytes: int,
    sm_count: int,
) -> int:
    num_n = (s_kv + bn - 1) // bn
    base_ctas = b * h_kv * num_n
    if base_ctas >= sm_count * 4:
        return 1
    target_split = max(1, (sm_count * 4 + base_ctas - 1) // max(1, base_ctas))
    best = 1
    for split in range(1, min(gqa, target_split) + 1):
        if gqa % split != 0:
            continue
        if split == 1 or 2 * b * h_kv * split * s_kv * d * elem_bytes <= _BWD_DKDV_SCRATCH_BUDGET_BYTES:
            best = split
    return best


class _GptOssSinkFlashAttn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sinks: torch.Tensor | None,
        scale: float,
        sliding_window: int | None,
        doc_id: torch.Tensor | None,
        doc_start: torch.Tensor | None,
        doc_end: torch.Tensor | None,
        pad_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        triton, fwd_kernel, _, _ = _get_sink_attn_kernels()
        b, hq, sq, d = q.shape
        _, hkv, skv, _ = k.shape
        gqa = hq // hkv
        has_sinks = sinks is not None
        has_sliding = sliding_window is not None and sliding_window > 0
        has_doc = doc_id is not None
        has_pad = pad_mask is not None
        is_fp32 = q.dtype == torch.float32
        major, _ = _device_arch(q.device.index)

        out = torch.empty((b, sq, hq, d), device=q.device, dtype=q.dtype)
        lse = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)

        if is_fp32:
            bm, bn, nw, ns = 64, 32, 4, 2
        elif d <= 64:
            bm = 64 if sq <= 256 else 128
            bn = 64
            nw = 4
            ns = 4 if major >= 9 else 3
        else:
            bm, bn, nw, ns = 64, 64, 4, 2

        sinks_c = sinks.contiguous() if has_sinks else q
        d_dummy = q
        stride_db = 0 if (not has_doc or doc_id.shape[0] == 1) else doc_id.stride(0)
        stride_dm = doc_id.stride(1) if has_doc else 0
        stride_pb = pad_mask.stride(0) if has_pad else 0
        stride_pm = pad_mask.stride(1) if has_pad else 0

        fwd_kernel[(triton.cdiv(sq, bm), b * hq)](
            q,
            k,
            v,
            sinks_c,
            out,
            lse,
            doc_id if has_doc else d_dummy,
            doc_start if has_doc else d_dummy,
            pad_mask if has_pad else d_dummy,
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
            stride_db,
            stride_dm,
            stride_pb,
            stride_pm,
            hq,
            sq,
            skv,
            float(scale) * _LOG2E,
            int(sliding_window or 0),
            HEAD_DIM=d,
            GQA_GROUP=gqa,
            HAS_SINKS=has_sinks,
            HAS_SLIDING=has_sliding,
            HAS_DOC=has_doc,
            HAS_PAD_MASK=has_pad,
            IS_FP32=is_fp32,
            BLOCK_M=bm,
            BLOCK_N=bn,
            num_warps=nw,
            num_stages=ns,
        )

        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(
                q,
                k,
                v,
                sinks_c if has_sinks else None,
                out,
                lse,
                doc_id,
                doc_start,
                doc_end,
                pad_mask,
            )
            ctx.scale = float(scale)
            ctx.sliding_window = int(sliding_window or 0)
            ctx.has_sinks = has_sinks
            ctx.sinks_dtype = sinks.dtype if has_sinks else None
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        triton, _, delta_kernel, dkdv_kernel = _get_sink_attn_kernels()
        dq_kernel = _get_sink_attn_dq_kernel()
        q, k, v, sinks_c, out, lse, doc_id, doc_start, doc_end, pad_mask = ctx.saved_tensors
        b, hq, sq, d = q.shape
        _, hkv, skv, _ = k.shape
        gqa = hq // hkv
        has_sliding = ctx.sliding_window > 0
        has_doc = doc_id is not None
        has_pad = pad_mask is not None
        is_fp32 = q.dtype == torch.float32
        major, sm_count = _device_arch(q.device.index)

        do = do.contiguous()
        need_dq, need_dk, need_dv, need_dsink = ctx.needs_input_grad[:4]
        compute_dsink = bool(need_dsink and ctx.has_sinks)

        delta_bm = 64
        num_delta_m = triton.cdiv(sq, delta_bm)
        delta = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)
        dsink_partial = (
            torch.empty((b, hq, num_delta_m), device=q.device, dtype=torch.float32) if compute_dsink else delta
        )

        delta_kernel[(num_delta_m, b * hq)](
            out,
            do,
            lse,
            sinks_c if compute_dsink else q,
            delta,
            dsink_partial,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            do.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            dsink_partial.stride(0) if compute_dsink else 0,
            dsink_partial.stride(1) if compute_dsink else 0,
            dsink_partial.stride(2) if compute_dsink else 0,
            hq,
            sq,
            HEAD_DIM=d,
            COMPUTE_DSINK=compute_dsink,
            BLOCK_M=delta_bm,
            num_warps=4,
        )

        dsink = dsink_partial.sum(dim=(0, 2)).to(ctx.sinks_dtype) if compute_dsink else None

        d_dummy = q
        stride_db = 0 if (not has_doc or doc_id.shape[0] == 1) else doc_id.stride(0)
        stride_dm = doc_id.stride(1) if has_doc else 0
        stride_pb = pad_mask.stride(0) if has_pad else 0
        stride_pm = pad_mask.stride(1) if has_pad else 0

        dk: torch.Tensor | None = None
        dv: torch.Tensor | None = None
        if need_dk or need_dv:
            if is_fp32:
                bm, bn, nw, ns = 32, 32, 4, 2
            elif d <= 64:
                bm, bn, nw = 64, 64, 4
                ns = 3 if major >= 9 else 2
            else:
                bm, bn, nw, ns = 32, 32, 4, 2
            gqa_split = _pick_gqa_split(b, hkv, gqa, skv, d, bn, k.element_size(), sm_count)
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
                doc_end if has_doc else d_dummy,
                pad_mask if has_pad else d_dummy,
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
                stride_db,
                stride_dm,
                stride_pb,
                stride_pm,
                h_out,
                sq,
                skv,
                ctx.scale,
                ctx.scale * _LOG2E,
                ctx.sliding_window,
                HEAD_DIM=d,
                GQA_LOOP=gqa_loop,
                GQA_GROUP=gqa,
                HAS_SLIDING=has_sliding,
                HAS_DOC=has_doc,
                HAS_PAD_MASK=has_pad,
                IS_FP32=is_fp32,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
            )
            if gqa_split == 1:
                dk = dk_buf if need_dk else None
                dv = dv_buf if need_dv else None
            else:
                dk = (
                    dk_buf.view(b, hkv, gqa_split, skv, d).sum(dim=2, dtype=torch.float32).to(k.dtype)
                    if need_dk
                    else None
                )
                dv = (
                    dv_buf.view(b, hkv, gqa_split, skv, d).sum(dim=2, dtype=torch.float32).to(v.dtype)
                    if need_dv
                    else None
                )

        dq: torch.Tensor | None = None
        if need_dq:
            if is_fp32:
                bm, bn, nw, ns = 32, 32, 4, 2
            elif d <= 64:
                bm, bn, nw = 64, 64, 4
                ns = 3 if major >= 9 else 2
            else:
                bm, bn, nw, ns = 32, 32, 4, 2
            dq = torch.empty_like(q)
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
                pad_mask if has_pad else d_dummy,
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
                stride_db,
                stride_dm,
                stride_pb,
                stride_pm,
                hq,
                sq,
                skv,
                ctx.scale,
                ctx.scale * _LOG2E,
                ctx.sliding_window,
                HEAD_DIM=d,
                GQA_GROUP=gqa,
                HAS_SLIDING=has_sliding,
                HAS_DOC=has_doc,
                HAS_PAD_MASK=has_pad,
                IS_FP32=is_fp32,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
            )

        return dq, dk, dv, dsink, None, None, None, None, None, None


def gpt_oss_sink_flash_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor | None,
    *,
    scale: float,
    sliding_window: int | None = None,
    position_ids: torch.Tensor | None = None,
    pad_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused deterministic Triton FlashAttention with live/frozen/trainable sinks, GQA, sliding window, and packing."""
    b, _, sq, _ = query.shape
    doc_id = doc_start = doc_end = None
    if (
        position_ids is not None
        and position_ids.ndim == 2
        and position_ids.shape[1] == sq
        and position_ids.shape[0] in (1, b)
    ):
        doc_id, doc_start, doc_end = doc_bounds_from_position_ids(position_ids)
    if pad_mask is not None:
        pad_mask = pad_mask.to(torch.int8).contiguous()
    return _GptOssSinkFlashAttn.apply(
        query,
        key,
        value,
        sinks,
        float(scale),
        sliding_window,
        doc_id,
        doc_start,
        doc_end,
        pad_mask,
    )


def _eager_sink_fallback(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float,
    sliding_window: int | None,
    sinks: torch.Tensor | None,
    position_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, hq, sq, _ = query.shape
    hkv, skv = key.shape[1], key.shape[2]
    gqa = hq // hkv
    if gqa > 1:
        key_states = key[:, :, None, :, :].expand(b, hkv, gqa, skv, key.shape[-1]).reshape(b, hq, skv, key.shape[-1])
        value_states = (
            value[:, :, None, :, :].expand(b, hkv, gqa, skv, value.shape[-1]).reshape(b, hq, skv, value.shape[-1])
        )
    else:
        key_states, value_states = key, value
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None and attention_mask.ndim == 4:
        attn_weights = attn_weights + attention_mask
    else:
        q_pos = torch.arange(sq, device=query.device) + (skv - sq)
        k_pos = torch.arange(skv, device=query.device)
        valid = k_pos[None, :] <= q_pos[:, None]
        if sliding_window is not None and sliding_window > 0:
            valid = valid & ((q_pos[:, None] - k_pos[None, :]) < sliding_window)
        valid = valid.unsqueeze(0).unsqueeze(0)
        if (
            position_ids is not None
            and sq == skv
            and position_ids.ndim == 2
            and position_ids.shape[1] == sq
            and position_ids.shape[0] in (1, b)
        ):
            doc_id, _, _ = doc_bounds_from_position_ids(position_ids)
            valid = valid & (doc_id[:, None, :, None] == doc_id[:, None, None, :])
        if attention_mask is not None and attention_mask.ndim == 2:
            valid = valid & (attention_mask[:, None, None, :] != 0)
        attn_weights = attn_weights.masked_fill(~valid, float("-inf"))

    if sinks is not None:
        sinks_exp = sinks.to(attn_weights.dtype).reshape(1, -1, 1, 1).expand(b, -1, sq, -1)
        combined = torch.cat([attn_weights, sinks_exp], dim=-1)
        combined = combined - combined.max(dim=-1, keepdim=True).values
        probs = F.softmax(combined, dim=-1, dtype=combined.dtype)[..., :-1]
    else:
        probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(value_states.dtype)
    probs = F.dropout(probs, p=dropout, training=module.training).to(value_states.dtype)
    attn_output = torch.matmul(probs, value_states).transpose(1, 2).contiguous()
    return attn_output, probs


def _can_use_sink_flash(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float,
    sinks: torch.Tensor | None,
) -> bool:
    if not (_SINK_FLASH_ENABLED and query.is_cuda and query.numel() > 0):
        return False
    if dropout > 0.0 and module.training:
        return False
    if query.shape[2] != key.shape[2] or key.shape[2] != value.shape[2]:
        return False
    if (
        query.shape[-1] not in _SUPPORTED_HEAD_DIMS
        or key.shape[-1] != query.shape[-1]
        or value.shape[-1] != query.shape[-1]
    ):
        return False
    if query.shape[1] % key.shape[1] != 0:
        return False
    if query.dtype not in _SUPPORTED_DTYPES or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if any(type(t) is not torch.Tensor for t in (query, key, value)):
        return False
    if sinks is not None and (
        not isinstance(sinks, torch.Tensor)
        or getattr(sinks, "_local_tensor", None) is not None
        or sinks.device != query.device
        or sinks.ndim != 1
        or sinks.shape[0] != query.shape[1]
    ):
        return False
    if attention_mask is not None:
        if attention_mask.ndim != 2 or attention_mask.shape != (query.shape[0], key.shape[2]):
            return False
        if attention_mask.dtype not in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.int64):
            return False
    return True


def gpt_oss_sink_flash_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    s_aux: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Transformers attention interface for GPT-OSS with live/frozen/trainable attention sinks."""
    sinks = s_aux if s_aux is not None else getattr(module, "sinks", None)
    position_ids = kwargs.get("position_ids")
    if _can_use_sink_flash(module, query, key, value, attention_mask, float(dropout), sinks):
        out = gpt_oss_sink_flash_attn(
            query,
            key,
            value,
            sinks,
            scale=float(scaling),
            sliding_window=sliding_window,
            position_ids=position_ids,
            pad_mask=attention_mask,
        )
        return out, None
    return _eager_sink_fallback(
        module,
        query,
        key,
        value,
        attention_mask,
        float(scaling),
        float(dropout),
        sliding_window,
        sinks,
        position_ids,
    )


def register_gpt_oss_sink_flash() -> str:
    """Register ``gpt_oss_triton_sinks`` in transformers' attention and mask tables. Idempotent."""
    install_fused_peft_lora()
    if GPT_OSS_SINK_FLASH not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(GPT_OSS_SINK_FLASH, gpt_oss_sink_flash_attention)
    if GPT_OSS_SINK_FLASH not in ALL_MASK_ATTENTION_FUNCTIONS:
        ALL_MASK_ATTENTION_FUNCTIONS.register(GPT_OSS_SINK_FLASH, flash_attention_mask)
    return GPT_OSS_SINK_FLASH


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
