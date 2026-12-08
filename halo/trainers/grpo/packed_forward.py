"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

from typing import NamedTuple

import torch

from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.attention.selection import effective_attn_implementation
from halo.models.moe.family_specs import attention_reads_row_positions
from halo.models.segment_markers import (
    SegmentMarkers,
    find_unmarked_sequence_mixer,
    has_dense_packing_leak,
    packed_row_segment_kwargs,
    packing_isolation_is_measured,
)


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document, which runs as the per-row path does); ``hidden_index`` the flat positions whose hidden states predict each
    row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor


def build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
) -> PackedRows:
    """Rows ``input_ids[i, lo:hi]`` for ``(lo, hi)`` in ``spans``, flattened. ``widths[i]`` is how many trailing
    positions row ``i`` scores (the per-row path's ``hidden[:, :-1][:, -width:]``), so its hidden positions are the
    ``width`` before its last token."""
    row_width = input_ids.size(1)
    lengths = [hi - lo for lo, hi in spans]
    ends = torch.tensor(lengths).cumsum(0).tolist()
    source = torch.cat([torch.arange(i * row_width + lo, i * row_width + hi) for i, (lo, hi) in enumerate(spans)])
    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    hidden_index = torch.cat([torch.arange(end - 1 - width, end - 1) for end, width in zip(ends, widths, strict=True)])
    device = input_ids.device
    kwargs = packed_row_segment_kwargs(positions, markers)
    moved = {id(value): value.to(device, non_blocking=True) for value in kwargs.values() if torch.is_tensor(value)}
    return PackedRows(
        input_ids.reshape(-1)[source.to(device, non_blocking=True)].unsqueeze(0),
        positions.to(device, non_blocking=True),
        {key: moved.get(id(value), value) for key, value in kwargs.items()},
        hidden_index.to(device, non_blocking=True),
    )


def packs_rows_by_position_ids(model_config) -> bool:
    """Whether a batch's rows may run as one packed row on this model. ``sdpa_flex_sliding`` builds its masks from the
    row's ``position_ids``, so each document keeps its own causal and sliding window; a family whose attention reads the
    row index, or whose mixers carry state across documents, stays padded."""
    return (
        effective_attn_implementation(model_config) == SDPA_FLEX_SLIDING
        and packing_isolation_is_measured(model_config)
        and not has_dense_packing_leak(model_config)
        and not attention_reads_row_positions(model_config)
        and find_unmarked_sequence_mixer(model_config) is None
    )
