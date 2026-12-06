"""Per-document causal SDPA for a packed ``[1, N]`` row. transformers isolates the row's documents on ``sdpa`` with an
``[N, N]`` block mask, one masked call over every pair of the row's tokens; a document's own causal call takes SDPA's
flash kernel and costs its own length squared. A document may also read the keys and values of one earlier document
in full (a prompt its completion continues), so rows that share a prompt run it once."""

from itertools import pairwise
from typing import NamedTuple

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.introspection.config_access import config_model_types

# Families measured on it. A sliding window, position bias or sink reaches SDPA through the mask this dispatch drops,
# so a family with one is not listed.
_PER_DOCUMENT_SDPA_MODEL_TYPES = frozenset({"qwen3", "qwen3_moe"})
_BOUNDS_ATTR = "_halo_document_bounds"
_DISPATCH_ATTR = "_halo_per_document_sdpa"


class DocumentBounds(NamedTuple):
    """``edges`` is the host copy of ``cu_seq_lens``, so no layer reads it back from the device. ``prefix_of[i]`` is the
    document whose keys and values document ``i`` reads in full before its own causal span, or ``None``."""

    edges: tuple[int, ...]
    prefix_of: tuple[int | None, ...]
    masks: dict[tuple[int, int], torch.Tensor]


def attach_document_bounds(
    cu_seq_lens: torch.Tensor, edges: tuple[int, ...], prefix_of: tuple[int | None, ...] | None = None
) -> None:
    """For a row forwarded without an attention mask only: the dispatch drops the block mask transformers builds from
    its positions."""
    prefix_of = prefix_of or (None,) * (len(edges) - 1)
    setattr(cu_seq_lens, _BOUNDS_ATTR, DocumentBounds(edges, prefix_of, {}))


def _prefix_mask(bounds: DocumentBounds, length: int, prefix: int, like: torch.Tensor) -> torch.Tensor:
    """SDPA's ``is_causal`` aligns a short query block to the top left of the keys; this one reads every prefix key and
    then its own causally."""
    if (length, prefix) not in bounds.masks:
        mask = torch.ones(length, prefix + length, dtype=torch.bool, device=like.device).tril_(prefix)
        bounds.masks[length, prefix] = mask[None, None]
    return bounds.masks[length, prefix]


def _per_document(sdpa):
    def attention(module, query, key, value, attention_mask, **kwargs):
        bounds = getattr(kwargs.get("cu_seq_lens_q"), _BOUNDS_ATTR, None)
        if bounds is None:
            return sdpa(module, query, key, value, attention_mask, **kwargs)
        spans = list(pairwise(bounds.edges))
        documents = []
        for (lo, hi), prefix in zip(spans, bounds.prefix_of, strict=True):
            if prefix is None:
                documents.append(
                    sdpa(module, query[:, :, lo:hi], key[:, :, lo:hi], value[:, :, lo:hi], None, **kwargs)[0]
                )
                continue
            prefix_lo, prefix_hi = spans[prefix]
            keys = torch.cat([key[:, :, prefix_lo:prefix_hi], key[:, :, lo:hi]], dim=2)
            values = torch.cat([value[:, :, prefix_lo:prefix_hi], value[:, :, lo:hi]], dim=2)
            mask = _prefix_mask(bounds, hi - lo, prefix_hi - prefix_lo, query)
            documents.append(sdpa(module, query[:, :, lo:hi], keys, values, mask, **kwargs)[0])
        return torch.cat(documents, dim=1), None

    setattr(attention, _DISPATCH_ATTR, True)
    return attention


def ensure_per_document_sdpa(model_config, attn_implementation: str | None) -> bool:
    """Whether a packed row of this model runs per document on ``sdpa``, installing the dispatch in the ``sdpa`` slot
    on first use. It stays installed: a checkpointed layer reads the slot again when backward recomputes it."""
    if attn_implementation != "sdpa" or _PER_DOCUMENT_SDPA_MODEL_TYPES.isdisjoint(config_model_types(model_config)):
        return False
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    if not getattr(sdpa, _DISPATCH_ATTR, False):
        ALL_ATTENTION_FUNCTIONS["sdpa"] = _per_document(sdpa)
    return True
