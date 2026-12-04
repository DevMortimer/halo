"""Per-document causal SDPA for a packed ``[1, N]`` row. transformers isolates the row's documents on ``sdpa`` with an
``[N, N]`` block mask, one masked call over every pair of the row's tokens; a document's own causal call takes SDPA's
flash kernel and costs its own length squared."""

from itertools import pairwise

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.introspection.config_access import config_model_types

# Families measured on it. A sliding window, position bias or sink reaches SDPA through the mask this dispatch drops,
# so a family with one is not listed.
_PER_DOCUMENT_SDPA_MODEL_TYPES = frozenset({"qwen3"})
_BOUNDS_ATTR = "_halo_document_bounds"
_DISPATCH_ATTR = "_halo_per_document_sdpa"


def attach_document_bounds(cu_seq_lens: torch.Tensor, bounds: tuple[int, ...]) -> None:
    """``bounds`` is the host copy of ``cu_seq_lens``, so no layer reads it back from the device. For a row forwarded
    without an attention mask only: the dispatch drops the block mask transformers builds from its positions."""
    setattr(cu_seq_lens, _BOUNDS_ATTR, bounds)


def _per_document(sdpa):
    def attention(module, query, key, value, attention_mask, **kwargs):
        bounds = getattr(kwargs.get("cu_seq_lens_q"), _BOUNDS_ATTR, None)
        if bounds is None:
            return sdpa(module, query, key, value, attention_mask, **kwargs)
        documents = [
            sdpa(module, query[:, :, lo:hi], key[:, :, lo:hi], value[:, :, lo:hi], None, **kwargs)[0]
            for lo, hi in pairwise(bounds)
        ]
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
