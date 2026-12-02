"""Pack weights into ~1GB buffers and broadcast each as one NCCL op, alternating CUDA streams (the wire format is
vendored from vLLM v0.18.0, Apache-2.0), and the send-buffer bookkeeping the staging shares: the caching allocator
reuses a block only for the stream that allocated it and knows another stream's reads only once recorded."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from halo.kernels.sparse_weight_sync import (
    DELTA_MODE_BYTEPLANE,
    DELTA_MODE_DENSE,
    DELTA_MODE_SPARSE,
    DELTA_MODE_UNCHANGED,
    SparseDeltaPayload,
    bf16_merge_byteplanes_,
    sparse_scatter_bf16_,
)
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S, bounded_stream_sync
from halo.weight_sync.transport.pynccl import PyNcclCommunicator

PACKED_BUFFER_BYTES = 1024 * 1024 * 1024
PACKED_NUM_BUFFERS = 2


def allocate_send_buffer(
    nbytes: int,
    device: torch.device | None,
    *,
    pool_stream: torch.cuda.Stream,
    send_stream: torch.cuda.Stream,
) -> torch.Tensor:
    """A ``uint8`` send buffer drawn from ``pool_stream``'s pool and held for ``send_stream``, which must already wait
    on ``pool_stream``. Drawn from the caller's stream, it returns to the pool the next client and the training step
    use instead of stranding one per reconnect."""
    with torch.cuda.stream(pool_stream):
        buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
    buffer.record_stream(send_stream)
    return buffer


def hold_for_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """Keep a CUDA ``tensor`` from reuse until ``stream``'s queued reads retire, as the caller drops a chunk's
    snapshots on the engine's reply, possibly before the send stream read them."""
    if tensor.is_cuda:
        tensor.record_stream(stream)


def pack_tensors(tensors: Sequence[torch.Tensor], buffer_size_bytes: int = PACKED_BUFFER_BYTES) -> list[torch.Tensor]:
    """``tensors`` concatenated as bytes on the current stream, into buffers that each close once past
    ``buffer_size_bytes``. ``buffer_size_bytes`` and :data:`PACKED_NUM_BUFFERS` are wire parameters the consumer
    unpacks with."""
    groups: list[list[torch.Tensor]] = [[]]
    size = 0
    for tensor in tensors:
        flat = tensor.contiguous().view(torch.uint8).view(-1)
        groups[-1].append(flat)
        size += flat.numel()
        if size > buffer_size_bytes:
            groups.append([])
            size = 0
    return [torch.cat(group, dim=0) for group in groups if group]


def broadcast_packed(
    buffers: Sequence[torch.Tensor],
    group: PyNcclCommunicator,
    streams: list[torch.cuda.Stream],
    *,
    ready: torch.cuda.Event | None,
) -> None:
    """Broadcast each of ``buffers`` as one NCCL op, on one of ``streams`` per buffer in turn, once ``ready`` (recorded
    by the packing) has passed. The buffers are only read, so any number of communicators may send the same ones."""
    if len(streams) != PACKED_NUM_BUFFERS:
        raise ValueError(f"streams must match PACKED_NUM_BUFFERS ({PACKED_NUM_BUFFERS}), got {len(streams)}")
    for index, buffer in enumerate(buffers):
        stream = streams[index % PACKED_NUM_BUFFERS]
        # A server death mid-sync raises here instead of hanging the broadcast.
        bounded_stream_sync(stream, timeout_s=CHUNK_SYNC_TIMEOUT_S, what="packed weight broadcast", abort=group.abort)
        with torch.cuda.stream(stream):
            if ready is not None:
                stream.wait_event(ready)
            hold_for_stream(buffer, stream)
            group.broadcast(buffer)


@dataclass(slots=True)
class SparseDeltaManifestEntry:
    """Wire descriptor for one parameter inside a packed sparse-delta broadcast buffer."""

    name: str
    mode: int
    dtype: str
    shape: tuple[int, ...]
    numel: int
    nnz: int
    buffer_index: int
    byte_offset: int
    byte_length: int
    indices_nbytes: int = 0


def pack_sparse_deltas(
    payloads: Sequence[SparseDeltaPayload],
    buffer_size_bytes: int = PACKED_BUFFER_BYTES,
) -> tuple[list[torch.Tensor], list[SparseDeltaManifestEntry]]:
    """Pack sparse, dense, byte-plane, and unchanged weight updates into flat ``uint8`` NCCL buffers.
    Unchanged parameters emit zero wire bytes; sparse entries pack ``(int32 idx, int16 val)`` contiguously."""
    groups: list[list[torch.Tensor]] = [[]]
    group_sizes: list[int] = [0]
    manifest: list[SparseDeltaManifestEntry] = []

    for payload in payloads:
        if payload.mode == DELTA_MODE_UNCHANGED:
            manifest.append(
                SparseDeltaManifestEntry(
                    name=payload.name,
                    mode=DELTA_MODE_UNCHANGED,
                    dtype=payload.dtype_name,
                    shape=payload.shape,
                    numel=payload.numel,
                    nnz=0,
                    buffer_index=-1,
                    byte_offset=0,
                    byte_length=0,
                )
            )
            continue

        if payload.mode == DELTA_MODE_SPARSE:
            assert payload.indices is not None and payload.values is not None
            idx_u8 = payload.indices.contiguous().view(torch.uint8).reshape(-1)
            val_u8 = payload.values.contiguous().view(torch.uint8).reshape(-1)
            parts = [idx_u8, val_u8]
            indices_nbytes = idx_u8.numel()
            entry_bytes = indices_nbytes + val_u8.numel()
        elif payload.mode == DELTA_MODE_BYTEPLANE:
            assert payload.hi_bytes is not None and payload.lo_bytes is not None
            hi_u8 = payload.hi_bytes.contiguous().reshape(-1)
            lo_u8 = payload.lo_bytes.contiguous().reshape(-1)
            parts = [hi_u8, lo_u8]
            indices_nbytes = hi_u8.numel()
            entry_bytes = indices_nbytes + lo_u8.numel()
        elif payload.mode == DELTA_MODE_DENSE:
            assert payload.dense_tensor is not None
            raw_u8 = payload.dense_tensor.contiguous().view(torch.uint8).reshape(-1)
            parts = [raw_u8]
            indices_nbytes = 0
            entry_bytes = raw_u8.numel()
        else:
            raise ValueError(f"Unsupported sparse delta mode: {payload.mode}")

        # Keep 4-byte alignment so receiver views into int32 indices / int16 values never misalign.
        cur_size = group_sizes[-1]
        pad = (-cur_size) & 3
        if pad and groups[-1]:
            groups[-1].append(torch.zeros(pad, dtype=torch.uint8, device=parts[0].device))
            cur_size += pad
            group_sizes[-1] = cur_size

        buf_idx = len(groups) - 1
        byte_offset = cur_size
        groups[-1].extend(parts)
        group_sizes[-1] = cur_size + entry_bytes
        manifest.append(
            SparseDeltaManifestEntry(
                name=payload.name,
                mode=payload.mode,
                dtype=payload.dtype_name,
                shape=payload.shape,
                numel=payload.numel,
                nnz=payload.nnz,
                buffer_index=buf_idx,
                byte_offset=byte_offset,
                byte_length=entry_bytes,
                indices_nbytes=indices_nbytes,
            )
        )
        if group_sizes[-1] > buffer_size_bytes:
            groups.append([])
            group_sizes.append(0)

    buffers = [torch.cat(group, dim=0) for group in groups if group]
    return buffers, manifest


def unpack_and_apply_sparse_deltas(
    buffers: Sequence[torch.Tensor],
    manifest: Sequence[SparseDeltaManifestEntry],
    targets: dict[str, torch.Tensor],
) -> dict[str, int]:
    """Apply received sparse/dense/byte-plane buffers in place onto rollout engine ``targets``."""
    applied = {"unchanged": 0, "sparse": 0, "dense": 0, "byteplane": 0}
    for entry in manifest:
        if entry.mode == DELTA_MODE_UNCHANGED:
            applied["unchanged"] += 1
            continue
        target = targets[entry.name]
        buf = buffers[entry.buffer_index]
        seg = buf[entry.byte_offset : entry.byte_offset + entry.byte_length]
        if entry.mode == DELTA_MODE_SPARSE:
            idx = seg[: entry.indices_nbytes].view(torch.int32)
            val = seg[entry.indices_nbytes :].view(torch.int16)
            sparse_scatter_bf16_(target, idx, val, nnz=entry.nnz)
            applied["sparse"] += 1
        elif entry.mode == DELTA_MODE_BYTEPLANE:
            hi = seg[: entry.indices_nbytes]
            lo = seg[entry.indices_nbytes :]
            bf16_merge_byteplanes_(hi, lo, target)
            applied["byteplane"] += 1
        elif entry.mode == DELTA_MODE_DENSE:
            if target.is_contiguous():
                target.view(torch.uint8).reshape(-1).copy_(seg)
            else:
                target.copy_(seg.view(target.dtype).view(target.shape))
            applied["dense"] += 1
        else:
            raise ValueError(f"Unsupported sparse delta mode: {entry.mode}")
    return applied
