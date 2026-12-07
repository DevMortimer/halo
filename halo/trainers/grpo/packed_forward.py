"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores.
Rows that share a prompt can instead pack that prompt once, ahead of their completions."""

from itertools import pairwise
from typing import NamedTuple

import torch

from halo.env import grpo_shared_prefix_kv_enabled
from halo.models.attention.packed_sdpa import attach_document_bounds
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs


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


def shared_prompt_groups(
    prompt_ids: torch.Tensor, spans: list[tuple[int, int]], n_comps: list[int]
) -> list[list[int]]:
    """Rows, two or more per group, whose real prompt tokens are the same and that score a completion. ``prompt_ids``
    is the host ``[B, P]`` left-padded prompt block; a row's prompt is ``prompt_ids[row, lo:]``. Empty with
    ``HALO_GRPO_SHARED_PREFIX_KV=0``."""
    if not grpo_shared_prefix_kv_enabled():
        return []
    groups: dict[tuple[int, ...], list[int]] = {}
    for row, ((lo, _), n_comp) in enumerate(zip(spans, n_comps, strict=True)):
        if n_comp > 0 and lo < prompt_ids.size(1):
            groups.setdefault(tuple(prompt_ids[row, lo:].tolist()), []).append(row)
    return [rows for rows in groups.values() if len(rows) > 1]


def build_shared_prompt_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    groups: list[list[int]],
    prompt_width: int,
) -> PackedRows:
    """:func:`build_packed_rows` with each of ``groups`` laid out as its prompt once and then each row's completion, at
    the positions that follow the prompt; a completion reads the prompt's keys and values (``packed_sdpa``). Every
    other row stays one document. Each row still scores its own ``width`` positions, in row order: its prompt's last
    position, which every row of the group reads, and its completion's all but last."""
    row_width = input_ids.size(1)
    group_of = {row: rows for rows in groups for row in rows}
    source, positions, edges, prefix_of = [], [], [0], []
    hidden_rows: list[list[int]] = [[] for _ in spans]

    def add_document(row: int, lo: int, hi: int, first_position: int, prefix: int | None) -> int:
        start = edges[-1]
        source.append(torch.arange(row * row_width + lo, row * row_width + hi))
        positions.append(torch.arange(first_position, first_position + hi - lo))
        edges.append(start + hi - lo)
        prefix_of.append(prefix)
        return start

    for row, (lo, hi) in enumerate(spans):
        rows = group_of.get(row)
        if rows is None:
            start = add_document(row, lo, hi, 0, None)
            hidden_rows[row] = list(range(start + hi - lo - 1 - widths[row], start + hi - lo - 1))
        elif row == rows[0]:
            prompt_document, prompt_length = len(prefix_of), prompt_width - lo
            prompt_start = add_document(row, lo, prompt_width, 0, None)
            for member in rows:
                completion_end = spans[member][1]
                start = add_document(member, prompt_width, completion_end, prompt_length, prompt_document)
                scored = range(start, start + completion_end - prompt_width - 1)
                hidden_rows[member] = [prompt_start + prompt_length - 1, *scored]
    device = input_ids.device
    cu_seq_lens = torch.tensor(edges, dtype=torch.int32).to(device, non_blocking=True)
    attach_document_bounds(cu_seq_lens, tuple(edges), tuple(prefix_of))
    longest = max(hi - lo for lo, hi in pairwise(edges))
    return PackedRows(
        input_ids.reshape(-1)[torch.cat(source).to(device, non_blocking=True)].unsqueeze(0),
        torch.cat(positions).unsqueeze(0).to(device, non_blocking=True),
        {"cu_seq_lens_q": cu_seq_lens, "cu_seq_lens_k": cu_seq_lens, "max_length_q": longest, "max_length_k": longest},
        torch.tensor([position for row in hidden_rows for position in row]).to(device, non_blocking=True),
    )
