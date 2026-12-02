"""Register-fused sparse BF16 delta weight sync primitives: Triton scatter/gather, ZipNN-style BF16 byte-plane
split/merge, and per-parameter GPU delta tracking with automatic dense fallback."""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.env import sparse_weight_sync_enabled as _env_sparse_weight_sync_enabled
from halo.env import sparse_weight_sync_threshold as _env_sparse_weight_sync_threshold


def to_local(tensor: Tensor) -> Tensor:
    """Return the local shard of a DTensor without importing halo.runtime; plain tensors pass through."""
    local = getattr(tensor, "_local_tensor", None)
    return local if isinstance(local, Tensor) else tensor


DELTA_MODE_UNCHANGED = 0
DELTA_MODE_SPARSE = 1
DELTA_MODE_DENSE = 2
DELTA_MODE_BYTEPLANE = 3

DEFAULT_SPARSE_DELTA_THRESHOLD = 0.15
SPARSE_DELTA_WIRE_VERSION = 1

_SCATTER_BLOCK_SIZE = 1024
_BYTEPLANE_BLOCK_SIZE = 1024


def sparse_weight_sync_enabled() -> bool:
    """Whether ``HALO_SPARSE_WEIGHT_SYNC`` enables register-fused BF16 delta tracking by default."""
    return _env_sparse_weight_sync_enabled()


def sparse_delta_threshold_from_env() -> float:
    """Maximum changed-element ratio before a tensor falls back to dense sync."""
    return _env_sparse_weight_sync_threshold(DEFAULT_SPARSE_DELTA_THRESHOLD)


@triton.jit
def _sparse_scatter_bf16_kernel(
    dst_ptr,
    idx_ptr,
    val_ptr,
    nnz_ptr,
    nnz_val,
    HAS_NNZ_PTR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.load(nnz_ptr) if HAS_NNZ_PTR else nnz_val
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    val = tl.load(val_ptr + offs, mask=mask, other=0)
    tl.store(dst_ptr + idx, val, mask=mask)


@triton.jit
def _sparse_gather_bf16_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    nnz_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < nnz_val
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    val = tl.load(src_ptr + idx, mask=mask, other=0)
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _bf16_split_byteplanes_kernel(
    src_ptr,
    hi_ptr,
    lo_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    bits = tl.load(src_ptr + offs, mask=mask, other=0).to(tl.uint16, bitcast=True)
    hi = (bits >> 8).to(tl.uint8)
    lo = (bits & 0xFF).to(tl.uint8)
    tl.store(hi_ptr + offs, hi, mask=mask)
    tl.store(lo_ptr + offs, lo, mask=mask)


@triton.jit
def _bf16_merge_byteplanes_kernel(
    hi_ptr,
    lo_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    hi = tl.load(hi_ptr + offs, mask=mask, other=0).to(tl.uint16)
    lo = tl.load(lo_ptr + offs, mask=mask, other=0).to(tl.uint16)
    bits = ((hi << 8) | lo).to(tl.int16, bitcast=True)
    tl.store(dst_ptr + offs, bits, mask=mask)


def sparse_scatter_bf16_(
    target: Tensor,
    indices: Tensor,
    values: Tensor,
    *,
    nnz: Tensor | int | None = None,
    max_nnz: int | None = None,
) -> Tensor:
    """Apply sparse ``(int32 indices, int16/bf16 values)`` in place onto ``target`` bit-identically.
    Passing a 0-dim GPU ``int32`` tensor for ``nnz`` with ``max_nnz`` keeps the launch 100% host-sync-free."""
    if target.dtype != torch.bfloat16:
        raise ValueError(f"sparse_scatter_bf16_ expects bfloat16 target, got {target.dtype}")
    if indices.dtype != torch.int32:
        indices = indices.to(torch.int32)
    val_i16 = values.view(torch.int16).reshape(-1)
    idx_flat = indices.reshape(-1)

    if isinstance(nnz, Tensor):
        grid_n = idx_flat.numel() if max_nnz is None else max_nnz
        if grid_n == 0:
            return target
        if target.is_cuda and target.is_contiguous():
            dst_i16 = target.view(torch.int16).reshape(-1)
            _sparse_scatter_bf16_kernel[(triton.cdiv(grid_n, _SCATTER_BLOCK_SIZE),)](
                dst_i16,
                idx_flat.contiguous(),
                val_i16.contiguous(),
                nnz,
                0,
                HAS_NNZ_PTR=True,
                BLOCK_SIZE=_SCATTER_BLOCK_SIZE,
                num_warps=8,
            )
            return target
        nnz_int = int(nnz.item())
    else:
        nnz_int = idx_flat.numel() if nnz is None else int(nnz)

    if nnz_int <= 0:
        return target

    if target.is_contiguous():
        dst_i16 = target.view(torch.int16).reshape(-1)
        if target.is_cuda:
            _sparse_scatter_bf16_kernel[(triton.cdiv(nnz_int, _SCATTER_BLOCK_SIZE),)](
                dst_i16,
                idx_flat.contiguous(),
                val_i16.contiguous(),
                idx_flat,
                nnz_int,
                HAS_NNZ_PTR=False,
                BLOCK_SIZE=_SCATTER_BLOCK_SIZE,
                num_warps=8,
            )
        else:
            dst_i16[idx_flat[:nnz_int].to(torch.int64)] = val_i16[:nnz_int]
        return target

    contig = target.contiguous()
    sparse_scatter_bf16_(contig, idx_flat, val_i16, nnz=nnz_int)
    target.copy_(contig)
    return target


def sparse_gather_bf16(source: Tensor, indices: Tensor, *, out: Tensor | None = None) -> Tensor:
    """Gather exact ``int16`` BF16 bit patterns at ``int32`` flat ``indices`` without ``int64`` index expansion."""
    if source.dtype != torch.bfloat16:
        raise ValueError(f"sparse_gather_bf16 expects bfloat16 source, got {source.dtype}")
    idx_flat = indices.contiguous().reshape(-1)
    if idx_flat.dtype != torch.int32:
        idx_flat = idx_flat.to(torch.int32)
    nnz = idx_flat.numel()
    if out is None:
        out = torch.empty(nnz, dtype=torch.int16, device=source.device)
    if nnz == 0:
        return out
    src_i16 = source.contiguous().view(torch.int16).reshape(-1)
    if source.is_cuda:
        _sparse_gather_bf16_kernel[(triton.cdiv(nnz, _SCATTER_BLOCK_SIZE),)](
            src_i16,
            idx_flat,
            out,
            nnz,
            BLOCK_SIZE=_SCATTER_BLOCK_SIZE,
            num_warps=8,
        )
    else:
        out.copy_(src_i16.index_select(0, idx_flat.to(torch.int64)))
    return out


def bf16_split_byteplanes(tensor: Tensor) -> tuple[Tensor, Tensor]:
    """Split a BF16 tensor into ZipNN-style ``(hi_bytes, lo_bytes)`` uint8 planes (sign+exponent, mantissa)."""
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"bf16_split_byteplanes expects bfloat16 tensor, got {tensor.dtype}")
    src = tensor.contiguous()
    n = src.numel()
    hi = torch.empty(n, dtype=torch.uint8, device=src.device)
    lo = torch.empty(n, dtype=torch.uint8, device=src.device)
    if n == 0:
        return hi, lo
    src_i16 = src.view(torch.int16).reshape(-1)
    if src.is_cuda:
        _bf16_split_byteplanes_kernel[(triton.cdiv(n, _BYTEPLANE_BLOCK_SIZE),)](
            src_i16,
            hi,
            lo,
            n,
            BLOCK_SIZE=_BYTEPLANE_BLOCK_SIZE,
            num_warps=8,
        )
    else:
        raw_u8 = src.view(torch.uint8).reshape(-1, 2)
        lo.copy_(raw_u8[:, 0])
        hi.copy_(raw_u8[:, 1])
    return hi, lo


def bf16_merge_byteplanes_(hi_bytes: Tensor, lo_bytes: Tensor, target: Tensor) -> Tensor:
    """Reconstruct BF16 ``target`` in place from ZipNN-style ``(hi_bytes, lo_bytes)`` planes bit-identically."""
    if target.dtype != torch.bfloat16:
        raise ValueError(f"bf16_merge_byteplanes_ expects bfloat16 target, got {target.dtype}")
    n = target.numel()
    if n == 0:
        return target
    hi = hi_bytes.contiguous().reshape(-1)
    lo = lo_bytes.contiguous().reshape(-1)
    if target.is_contiguous():
        if target.is_cuda:
            _bf16_merge_byteplanes_kernel[(triton.cdiv(n, _BYTEPLANE_BLOCK_SIZE),)](
                hi,
                lo,
                target.view(torch.int16).reshape(-1),
                n,
                BLOCK_SIZE=_BYTEPLANE_BLOCK_SIZE,
                num_warps=8,
            )
        else:
            raw_u8 = target.view(torch.uint8).reshape(-1, 2)
            raw_u8[:, 0].copy_(lo)
            raw_u8[:, 1].copy_(hi)
        return target
    contig = torch.empty(target.shape, dtype=torch.bfloat16, device=target.device)
    bf16_merge_byteplanes_(hi, lo, contig)
    target.copy_(contig)
    return target


@dataclass(slots=True)
class SparseDeltaPayload:
    """One parameter's weight-sync update in unchanged, sparse delta, dense, or byte-plane form."""

    name: str
    mode: int
    shape: tuple[int, ...]
    dtype_name: str
    numel: int
    nnz: int
    dense_nbytes: int
    indices: Tensor | None = None
    values: Tensor | None = None
    dense_tensor: Tensor | None = None
    hi_bytes: Tensor | None = None
    lo_bytes: Tensor | None = None

    @property
    def wire_nbytes(self) -> int:
        if self.mode == DELTA_MODE_UNCHANGED:
            return 0
        if self.mode == DELTA_MODE_SPARSE:
            return self.nnz * 6
        return self.dense_nbytes


@dataclass(slots=True)
class ParamDeltaSlot:
    """Preallocated per-parameter sparse delta scratch buffer and version fencing state."""

    name: str
    param_ref: weakref.ref[Tensor]
    numel: int
    capacity: int
    indices: Tensor
    values: Tensor
    count: Tensor
    steps_since_sync: int = 0
    expected_version: int = -1
    force_full: bool = False


class WeightDeltaTracker:
    """Tracks register-fused BF16 weight mutations across one or more ``AdamWBF16.step()`` calls.

    Uses PyTorch's ``param._version`` as a monotonic fencing token so any mutation outside the tracked
    optimizer automatically falls back to a bit-exact full-tensor sync."""

    def __init__(
        self,
        *,
        sparse_threshold: float = DEFAULT_SPARSE_DELTA_THRESHOLD,
        byteplane_dense: bool = False,
        require_initial_full_sync: bool = False,
    ) -> None:
        if not 0.0 <= sparse_threshold <= 1.0:
            raise ValueError(f"sparse_threshold must lie in [0, 1], got {sparse_threshold}")
        self.sparse_threshold = float(sparse_threshold)
        self.byteplane_dense = bool(byteplane_dense)
        self.require_initial_full_sync = bool(require_initial_full_sync)
        self._slots_by_id: dict[int, ParamDeltaSlot] = {}
        self._slots_by_name: dict[str, ParamDeltaSlot] = {}

    def _capacity_for(self, numel: int) -> int:
        if numel <= 0 or self.sparse_threshold <= 0.0:
            return 0
        return min(numel, max(1, math.ceil(numel * self.sparse_threshold)))

    def _prune_dead_slots(self) -> None:
        dead_ids = [pid for pid, slot in self._slots_by_id.items() if slot.param_ref() is None]
        for pid in dead_ids:
            slot = self._slots_by_id.pop(pid, None)
            if slot is not None and self._slots_by_name.get(slot.name) is slot:
                self._slots_by_name.pop(slot.name, None)

    def register_or_get_slot(self, param: Tensor, name: str) -> ParamDeltaSlot:
        """Return this parameter's preallocated delta slot, allocating it lazily on first tracked step."""
        pid = id(param)
        local = to_local(param)
        numel = local.numel()
        slot = self._slots_by_id.get(pid)
        if (
            slot is not None
            and slot.param_ref() is param
            and slot.numel == numel
            and slot.count.device == local.device
        ):
            if slot.name != name:
                if self._slots_by_name.get(slot.name) is slot:
                    self._slots_by_name.pop(slot.name, None)
                slot.name = name
                self._slots_by_name[name] = slot
            return slot

        if len(self._slots_by_id) > 64:
            self._prune_dead_slots()
        capacity = self._capacity_for(numel)
        alloc_cap = max(1, capacity)
        slot = ParamDeltaSlot(
            name=name,
            param_ref=weakref.ref(param),
            numel=numel,
            capacity=capacity,
            indices=torch.empty(alloc_cap, dtype=torch.int32, device=local.device),
            values=torch.empty(alloc_cap, dtype=torch.int16, device=local.device),
            count=torch.zeros(1, dtype=torch.int32, device=local.device),
            steps_since_sync=0,
            expected_version=param._version,
            force_full=self.require_initial_full_sync,
        )
        self._slots_by_id[pid] = slot
        self._slots_by_name[name] = slot
        return slot

    def get_slot(self, *, param: Tensor | None = None, name: str | None = None) -> ParamDeltaSlot | None:
        if param is not None:
            slot = self._slots_by_id.get(id(param))
            if slot is not None and slot.param_ref() is param:
                return slot
        if name is not None:
            slot = self._slots_by_name.get(name)
            if slot is not None and slot.param_ref() is not None:
                return slot
        return None

    def check_version_before_step(self, slot: ParamDeltaSlot, param: Tensor) -> None:
        """Invalidate sparse history if ``param`` changed outside ``AdamWBF16.step()``."""
        if slot.expected_version >= 0 and param._version != slot.expected_version:
            slot.force_full = True

    def finalize_step(self, stepped: Sequence[tuple[ParamDeltaSlot, Tensor]]) -> None:
        """Record post-step fencing versions and step counts with zero host synchronization."""
        for slot, param in stepped:
            slot.expected_version = param._version
            slot.steps_since_sync += 1

    def record_eager_diff(
        self,
        slot: ParamDeltaSlot,
        old_bits: Tensor,
        new_bits: Tensor,
        skip: Tensor | None = None,
    ) -> None:
        """Record exact BF16 bit changes produced by the eager/CPU step path."""
        if skip is not None and bool(skip.item()):
            return
        if slot.force_full:
            return
        cur = int(slot.count.item())
        if cur > slot.capacity:
            return
        old_flat = old_bits.contiguous().view(torch.int16).reshape(-1)
        new_flat = new_bits.contiguous().view(torch.int16).reshape(-1)
        changed_idx = torch.nonzero(old_flat != new_flat, as_tuple=False).reshape(-1)
        n_changed = changed_idx.numel()
        if n_changed == 0:
            return
        if cur + n_changed > slot.capacity:
            slot.count.fill_(slot.capacity + 1)
            return
        slot.indices[cur : cur + n_changed].copy_(changed_idx.to(torch.int32))
        slot.values[cur : cur + n_changed].copy_(new_flat.index_select(0, changed_idx))
        slot.count.fill_(cur + n_changed)

    def _dense_payload(self, name: str, tensor: Tensor) -> SparseDeltaPayload:
        local = to_local(tensor).detach()
        dtype_name = str(local.dtype).split(".")[-1]
        if self.byteplane_dense and local.dtype == torch.bfloat16:
            hi, lo = bf16_split_byteplanes(local)
            return SparseDeltaPayload(
                name=name,
                mode=DELTA_MODE_BYTEPLANE,
                shape=tuple(local.shape),
                dtype_name=dtype_name,
                numel=local.numel(),
                nnz=local.numel(),
                dense_nbytes=local.nbytes,
                hi_bytes=hi,
                lo_bytes=lo,
            )
        contig = local.contiguous()
        return SparseDeltaPayload(
            name=name,
            mode=DELTA_MODE_DENSE,
            shape=tuple(contig.shape),
            dtype_name=dtype_name,
            numel=contig.numel(),
            nnz=contig.numel(),
            dense_nbytes=contig.nbytes,
            dense_tensor=contig,
        )

    def extract_payload(
        self,
        name: str,
        param: Tensor,
        *,
        clone_sparse: bool = True,
        force_dense: bool = False,
    ) -> SparseDeltaPayload:
        """Extract the smallest exact weight-sync payload for ``param`` (unchanged, sparse, or dense fallback)."""
        local = to_local(param).detach()
        if force_dense or local.dtype != torch.bfloat16 or not local.is_contiguous():
            return self._dense_payload(name, local)

        slot = self.get_slot(param=param, name=name)
        if slot is None or slot.force_full or slot.numel != local.numel():
            return self._dense_payload(name, local)
        live_param = slot.param_ref()
        if live_param is None:
            return self._dense_payload(name, local)
        if slot.expected_version >= 0 and live_param._version != slot.expected_version:
            return self._dense_payload(name, local)

        nnz = int(slot.count.item())
        dtype_name = str(local.dtype).split(".")[-1]
        if nnz == 0:
            return SparseDeltaPayload(
                name=name,
                mode=DELTA_MODE_UNCHANGED,
                shape=tuple(local.shape),
                dtype_name=dtype_name,
                numel=local.numel(),
                nnz=0,
                dense_nbytes=local.nbytes,
            )
        if nnz > slot.capacity:
            return self._dense_payload(name, local)

        if slot.steps_since_sync <= 1:
            indices = slot.indices[:nnz].clone() if clone_sparse else slot.indices[:nnz]
            values = slot.values[:nnz].clone() if clone_sparse else slot.values[:nnz]
            return SparseDeltaPayload(
                name=name,
                mode=DELTA_MODE_SPARSE,
                shape=tuple(local.shape),
                dtype_name=dtype_name,
                numel=local.numel(),
                nnz=nnz,
                dense_nbytes=local.nbytes,
                indices=indices,
                values=values,
            )

        # Multi-step accumulation: deduplicate indices so parallel scatter is 100% race-free, and gather latest bits.
        unique_idx = torch.unique(slot.indices[:nnz], sorted=True)
        unique_nnz = unique_idx.numel()
        if unique_nnz > slot.capacity:
            return self._dense_payload(name, local)
        final_vals = sparse_gather_bf16(local, unique_idx)
        return SparseDeltaPayload(
            name=name,
            mode=DELTA_MODE_SPARSE,
            shape=tuple(local.shape),
            dtype_name=dtype_name,
            numel=local.numel(),
            nnz=unique_nnz,
            dense_nbytes=local.nbytes,
            indices=unique_idx,
            values=final_vals,
        )

    def apply_slot_zero_sync_(self, param: Tensor, target: Tensor, *, name: str | None = None) -> None:
        """Apply a single-step tracked GPU slot onto ``target`` with zero host synchronization."""
        slot = self.get_slot(param=param, name=name)
        if slot is None:
            raise KeyError(f"parameter {name or id(param)!r} is not tracked")
        if slot.steps_since_sync > 1:
            raise ValueError("apply_slot_zero_sync_ requires single-step delta (steps_since_sync <= 1)")
        sparse_scatter_bf16_(target, slot.indices, slot.values, nnz=slot.count, max_nnz=slot.capacity)

    def mark_synced(self, params: Iterable[Tensor] | None = None) -> None:
        """Reset delta counters after a completed sync without freeing preallocated GPU scratch."""
        slots = (
            [s for p in params if (s := self.get_slot(param=p)) is not None]
            if params is not None
            else list(self._slots_by_id.values())
        )
        by_device: dict[torch.device, list[Tensor]] = {}
        for slot in slots:
            param = slot.param_ref()
            if param is None:
                continue
            by_device.setdefault(slot.count.device, []).append(slot.count)
            slot.steps_since_sync = 0
            slot.force_full = False
            slot.expected_version = param._version
        for counts in by_device.values():
            if len(counts) == 1:
                counts[0].zero_()
            else:
                torch._foreach_zero_(counts)

    def invalidate(self, params: Iterable[Tensor] | None = None) -> None:
        """Force the next weight sync to send full dense tensors (e.g. after reconnect or checkpoint restore)."""
        slots = (
            [s for p in params if (s := self.get_slot(param=p)) is not None]
            if params is not None
            else list(self._slots_by_id.values())
        )
        for slot in slots:
            slot.force_full = True

    @staticmethod
    def summarize_payloads(payloads: Sequence[SparseDeltaPayload]) -> dict[str, Any]:
        """Aggregate exact dense bytes, sparse wire bytes, compression ratio, and mode counts."""
        dense_bytes = sum(p.dense_nbytes for p in payloads)
        wire_bytes = sum(p.wire_nbytes for p in payloads)
        total_numel = sum(p.numel for p in payloads)
        changed_numel = sum(p.nnz for p in payloads)
        unchanged = sum(1 for p in payloads if p.mode == DELTA_MODE_UNCHANGED)
        sparse = sum(1 for p in payloads if p.mode == DELTA_MODE_SPARSE)
        dense = sum(1 for p in payloads if p.mode == DELTA_MODE_DENSE)
        byteplane = sum(1 for p in payloads if p.mode == DELTA_MODE_BYTEPLANE)
        compression_ratio = (
            float("inf")
            if wire_bytes == 0 and dense_bytes > 0
            else (dense_bytes / wire_bytes if wire_bytes > 0 else 1.0)
        )
        return {
            "num_tensors": len(payloads),
            "unchanged_tensors": unchanged,
            "sparse_tensors": sparse,
            "dense_tensors": dense,
            "byteplane_tensors": byteplane,
            "total_numel": total_numel,
            "changed_numel": changed_numel,
            "changed_pct": (changed_numel / total_numel * 100.0) if total_numel > 0 else 0.0,
            "dense_bytes": dense_bytes,
            "wire_bytes": wire_bytes,
            "compression_ratio": compression_ratio,
        }
