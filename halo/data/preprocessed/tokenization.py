"""Offline tokenization of a corpus: text and VLM rows to input_ids, attention_mask and baked labels."""

import functools
import hashlib
import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import tokenizers
import torch
from datasets import Dataset, Features
from jinja2 import TemplateError
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from transformers import AutoConfig, PreTrainedTokenizer

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS, reject_unsupported_media_parts, resolve_json_value
from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map, resolve_map_num_proc
from halo.data.pipeline.map_cache_key import _tokenizer_content_sig, carry_cache_key, rank_stable_dataset_id
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_row_processor, text_render_kwargs
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_engine import NativeTextTokenizer, encode_text_column_native
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import (
    VLM_GRID_COLUMNS,
    VLM_OUTPUT_FEATURES,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_backend import (
    GigatokenTokenizerProxy,
    install_processor_backend,
    resolve_tokenizer_backend,
    resolve_verified_gigatoken,
)
from halo.model_loading.tokenizer_setup import (
    record_special_token_id,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
)
from halo.runtime.ranks import get_global_world_size

try:
    import awkward as ak
except ImportError:
    ak = None

logger = logging.getLogger(__name__)

# Per-row data failures, dropped with a warning. Image errors are named rather than ``OSError``, so a full disk aborts.
_VLM_ROW_DATA_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FileNotFoundError,
    UnidentifiedImageError,
    DecompressionBombError,
    TemplateError,
)

# Rows the fully-masked-labels refusal probes at each end of a baked split.
_LABEL_PROBE_ROWS = 64


def _completion_only_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    extra_ignore_token_ids: tuple[int, ...] = (),
    span_policy: dict[str, bool] = PADDED_SPAN_POLICY,
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """By the span rule every runtime collator labels through, so a baked row masks exactly like an untouched one;
    ``span_policy`` is that collator's, ``extra_ignore_token_ids`` (image tokens) are masked on top."""
    ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    batch = {"input_ids": ids, "labels": ids.clone()}
    batch = mask_batch_to_completion_spans(
        batch,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=assistant_template,
        tokenizer=tokenizer,
        span_policy=span_policy,
        extra_ignore_token_ids=extra_ignore_token_ids,
        span_bounds=span_bounds,
    )
    return batch["labels"][0].tolist()


def resolve_label_eos_token_ids(config: PreprocessingConfig, tokenizer: PreTrainedTokenizer) -> frozenset[int]:
    """The bake's turn terminators, which close a row's last assistant turn and end a completion span: what
    :func:`~halo.data.turn_markers.resolve_eos_token_ids` reads off the checkpoint's model and generation configs, as
    a run reads them off its model once it has recorded an ``eos_token`` override on both. An unreadable model config
    raises: GLM-4's turn terminators are listed only there."""
    hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    generation_config = find_generation_config(config.model_name_or_path)
    if config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)
    return resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _drop_rejected_rows(
    tokenized: Dataset,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> Dataset:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    original_len = len(tokenized)
    tokenized = coordinated_filter(
        tokenized,
        is_valid_example,
        desc=f"filtering {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    filtered_len = len(tokenized)

    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during {stage} "
            f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
            f"Inspect one raw example against the config."
        )

    report_rejected_rows(original_len, filtered_len, context)
    return tokenized


def _reject_fully_masked_labels(tokenized: Dataset, split_name: str) -> None:
    """A mistyped assistant template masks everything without tripping the ``input_ids`` filters. Head and tail are
    probed, since an ordered dataset may open with legitimately masked rows."""
    total = len(tokenized)
    if total == 0 or "labels" not in tokenized.column_names:
        return
    indices = list(range(min(total, _LABEL_PROBE_ROWS)))
    if total > _LABEL_PROBE_ROWS:
        indices += list(range(max(total - _LABEL_PROBE_ROWS, _LABEL_PROBE_ROWS), total))
    probe = tokenized.select(indices)
    if all(all(v == LABEL_IGNORE_INDEX for v in row) for row in probe["labels"]):
        raise ValueError(
            f"Every probed label in '{split_name}' ({len(probe)} rows from head and tail) is "
            f"the ignore index ({LABEL_IGNORE_INDEX}): the assistant_message_template never "
            f"matched a rendered assistant turn, so this dataset would train ZERO tokens. "
            f"Check the template against the tokenizer's chat template before re-preprocessing."
        )


def _row_processor(
    config: PreprocessingConfig, tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int] | None
) -> Callable:
    """A packed raw-text artifact leaves the overflow to the strategy."""
    if config.mode == "text":
        return build_text_row_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
    return build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        add_generation_prompt=False,
        eos_token_ids=eos_token_ids,
        **text_render_kwargs(config),
    )


def _bake_labels(
    tokenized: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    eos_token_ids: frozenset[int] | None,
) -> Dataset:
    """Baked for good (the artifact's collators only pad): completion-only under the span policy of the collator that
    would have masked them, else none. Stored at ``input_ids``' integer width, which inference would widen."""
    if not config.train_on_completions_only:
        return tokenized
    marker = config.assistant_message_template
    response_token_ids = tokenize_response_template(marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker, eos_token_ids)
    span_policy = PACKED_SPAN_POLICY if config.pack_sequences else PADDED_SPAN_POLICY
    return coordinated_map(
        tokenized,
        lambda x: {
            "labels": _completion_only_labels(
                x["input_ids"],
                tokenizer,
                marker,
                response_token_ids,
                eos_token_ids=eos_token_ids,
                span_bounds=span_bounds,
                span_policy=span_policy,
            )
        },
        desc=f"masking completions in {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        features=Features({**tokenized.features, "labels": tokenized.features["input_ids"]}),
        # Two artifacts of one corpus can differ by the span policy alone.
        cache_key_extras={
            "completion_only": True,
            "assistant_template": marker,
            "eos_token_ids": sorted(eos_token_ids),
            "span_policy": span_policy,
        },
    )


def _arrow_table(dataset: Dataset) -> pa.Table:
    """Underlying Arrow table in logical dataset row order, honoring ``_indices`` from select/shuffle/split."""
    table = dataset.data.table
    if dataset._indices is not None:
        table = table.take(dataset._indices.column(0).combine_chunks())
    return table


def _lock_free_bpe_backend(backend: Any) -> Any:
    """Disable Rust BPE's shared RwLock word cache so multi-threaded ``encode_batch_fast`` scales without lock convoys."""
    raw = backend.to_str()
    idx = raw.find('"model":{')
    if idx < 0:
        return backend
    head = raw[idx : idx + 256]
    if '"type":"BPE"' not in head:
        return backend
    if '"cache_capacity":' in head:
        patched_head = re.sub(r'"cache_capacity":\s*(?:null|\d+)', '"cache_capacity":0', head, count=1)
    elif '"type":"BPE",' in head:
        patched_head = head.replace('"type":"BPE",', '"type":"BPE","cache_capacity":0,', 1)
    else:
        return backend
    try:
        return tokenizers.Tokenizer.from_str(raw[:idx] + patched_head + raw[idx + 256 :])
    except Exception:
        return backend


def _sample_nonempty_texts(text_col: pa.ChunkedArray, limit: int = 4) -> list[str]:
    """Up to ``limit`` non-empty strings spread across ``text_col`` for backend equivalence verification."""
    n = len(text_col)
    if n == 0:
        return []
    probes = [0, n // 3, (2 * n) // 3, n - 1]
    seen: set[int] = set()
    samples: list[str] = []
    for idx in probes:
        if idx in seen or idx < 0 or idx >= n:
            continue
        seen.add(idx)
        val = text_col[idx].as_py()
        if isinstance(val, str) and val:
            samples.append(val[:4096])
            if len(samples) >= limit:
                break
    return samples


def _arrow_chunk_to_gigatoken_input(chunk: pa.Array) -> Any | None:
    """Filter null/empty rows in Arrow and expose non-empty UTF-8 buffers zero-copy as an Awkward string array."""
    arr = chunk
    if arr.null_count > 0:
        arr = pc.filter(arr, pc.is_valid(arr))
    if len(arr) == 0:
        return None
    bufs = arr.buffers()
    off_dtype = np.int64 if pa.types.is_large_string(arr.type) else np.int32
    raw_offs = np.frombuffer(bufs[1], dtype=off_dtype)
    if arr.offset != 0 or len(raw_offs) != len(arr) + 1:
        raw_offs = raw_offs[arr.offset : arr.offset + len(arr) + 1]
    if np.any(np.diff(raw_offs) == 0):
        arr = pc.filter(arr, pc.greater(pc.utf8_length(arr), 0))
        if len(arr) == 0:
            return None
        bufs = arr.buffers()
        raw_offs = np.frombuffer(bufs[1], dtype=off_dtype)
        if arr.offset != 0 or len(raw_offs) != len(arr) + 1:
            raw_offs = raw_offs[arr.offset : arr.offset + len(arr) + 1]
    if ak is None:
        return arr.to_pylist()
    raw_offs_i64 = np.ascontiguousarray(raw_offs, dtype=np.int64)
    raw_data = np.frombuffer(bufs[2], dtype=np.uint8)
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(raw_offs_i64),
            ak.contents.NumpyArray(raw_data, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def _ak_ids_to_arrow(
    ak_ids: Any,
    *,
    eos_id: int | None,
    add_eos: bool,
    cap: int | None,
    emit_mask: bool,
    workers: int,
) -> pa.Table | None:
    """Convert gigatoken's awkward ``ListOffsetArray`` into an Arrow ``int32`` table with optional EOS and truncation."""
    layout = ak_ids.layout
    offsets = np.asarray(layout.offsets.data, dtype=np.int64)
    raw_vals = np.asarray(layout.content.data)
    values = raw_vals.view(np.int32) if raw_vals.dtype == np.uint32 else raw_vals.astype(np.int32, copy=False)
    n = len(offsets) - 1
    if n == 0:
        return None
    lens = np.diff(offsets)

    if add_eos and (cap is None or int(lens.max()) <= cap):
        new_offsets = offsets + np.arange(n + 1, dtype=np.int64)
        total_out = int(new_offsets[-1])
        out = np.empty(total_out, dtype=np.int32)
        n_threads = max(1, min(workers, n // 512)) if workers > 1 else 1
        step = (n + n_threads - 1) // n_threads

        def _scatter_eos(tid: int) -> None:
            r0 = tid * step
            r1 = min(r0 + step, n)
            if r0 >= r1:
                return
            src0, src1 = int(offsets[r0]), int(offsets[r1])
            dst0, dst1 = int(new_offsets[r0]), int(new_offsets[r1])
            sub_out = out[dst0:dst1]
            sub_eos = new_offsets[r0 + 1 : r1 + 1] - 1 - dst0
            mask = np.ones(dst1 - dst0, dtype=bool)
            mask[sub_eos] = False
            sub_out[sub_eos] = eos_id
            sub_out[mask] = values[src0:src1]

        if n_threads > 1:
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                list(pool.map(_scatter_eos, range(n_threads)))
        else:
            _scatter_eos(0)
    elif not add_eos and cap is None and int(lens.min()) > 0:
        new_offsets = offsets
        out = values
        total_out = len(values)
    else:
        kept_lens = np.minimum(lens, cap) if cap is not None else lens
        if add_eos:
            valid_idx = np.arange(n, dtype=np.int64)
            row_out = kept_lens + 1
        else:
            valid_idx = np.flatnonzero(kept_lens > 0)
            if len(valid_idx) == 0:
                return None
            row_out = kept_lens[valid_idx]
        m = len(valid_idx)
        new_offsets = np.empty(m + 1, dtype=np.int64)
        new_offsets[0] = 0
        np.cumsum(row_out, out=new_offsets[1:])
        total_out = int(new_offsets[-1])
        out = np.empty(total_out, dtype=np.int32)
        for out_i, src_i in enumerate(valid_idx):
            k = int(kept_lens[src_i])
            s0 = int(offsets[src_i])
            d0 = int(new_offsets[out_i])
            if k > 0:
                out[d0 : d0 + k] = values[s0 : s0 + k]
            if add_eos:
                out[d0 + k] = eos_id

    use_large = total_out >= (1 << 31)
    list_cls = pa.LargeListArray if use_large else pa.ListArray
    off_arr = pa.array(new_offsets if use_large else new_offsets.astype(np.int32, copy=False))
    ids_arr = list_cls.from_arrays(off_arr, pa.array(out))
    if not emit_mask:
        return pa.table({"input_ids": ids_arr})
    mask_arr = list_cls.from_arrays(off_arr, pa.array(np.ones(total_out, dtype=np.int8)))
    return pa.table({"input_ids": ids_arr, "attention_mask": mask_arr})


def _encode_text_column_gigatoken(
    text_col: pa.ChunkedArray,
    gt: Any,
    *,
    eos_id: int | None,
    add_eos: bool,
    cap: int | None,
    emit_mask: bool,
    workers: int,
) -> list[pa.Table]:
    """Encode every string chunk of ``text_col`` via gigatoken's Rust parallel bulk encoder."""
    tables: list[pa.Table] = []
    for chunk in text_col.chunks:
        gt_in = _arrow_chunk_to_gigatoken_input(chunk)
        if gt_in is None:
            continue
        ak_ids = gt.encode_batch(gt_in, parallel=(workers > 1))
        tbl = _ak_ids_to_arrow(ak_ids, eos_id=eos_id, add_eos=add_eos, cap=cap, emit_mask=emit_mask, workers=workers)
        if tbl is not None:
            tables.append(tbl)
    return tables


def _encode_text_column_hf(
    text_col: pa.ChunkedArray,
    backend: Any,
    *,
    eos_id: int | None,
    add_eos: bool,
    cap: int | None,
    emit_mask: bool,
    workers: int,
) -> list[pa.Table]:
    """Fallback multi-threaded GIL-free Rust ``encode_batch_fast`` from Arrow strings to ``int32`` Arrow lists."""
    n_rows = len(text_col)
    if workers > 1 and n_rows >= 512:
        backend = _lock_free_bpe_backend(backend)
    no_nulls = text_col.null_count == 0
    n_chunks = max(1, workers * 8) if workers > 1 else 1
    chunk_size = max(32, (n_rows + n_chunks - 1) // n_chunks)
    ranges = [(s, min(s + chunk_size, n_rows)) for s in range(0, n_rows, chunk_size)]

    def _encode_chunk(bounds: tuple[int, int]) -> pa.Table | None:
        start, end = bounds
        raw = text_col.slice(start, end - start).to_pylist()
        texts = [s for s in raw if s] if no_nulls else [s for s in raw if isinstance(s, str) and s]
        if not texts:
            return None
        encodings = backend.encode_batch_fast(texts, add_special_tokens=False)
        if add_eos:
            if cap is None:
                rows_ids = []
                append_row = rows_ids.append
                for enc in encodings:
                    ids = enc.ids
                    ids.append(eos_id)
                    append_row(ids)
            else:
                rows_ids = [enc.ids[:cap] + [eos_id] for enc in encodings]
        else:
            if cap is None:
                rows_ids = [ids for enc in encodings if (ids := enc.ids)]
            else:
                rows_ids = [ids[:cap] for enc in encodings if (ids := enc.ids)]
        if not rows_ids:
            return None
        ids_arr = pa.array(rows_ids, type=pa.list_(pa.int32()))
        if not emit_mask:
            return pa.table({"input_ids": ids_arr})
        total_toks = int(ids_arr.offsets[-1].as_py())
        mask_arr = pa.ListArray.from_arrays(ids_arr.offsets, pa.array(np.ones(total_toks, dtype=np.int8)))
        return pa.table({"input_ids": ids_arr, "attention_mask": mask_arr})

    if workers > 1 and len(ranges) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return [tbl for tbl in pool.map(_encode_chunk, ranges) if tbl is not None]
    return [tbl for tbl in (_encode_chunk(r) for r in ranges) if tbl is not None]


def _tokenize_text_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
) -> Dataset:
    """Fast raw-text tokenization directly from Arrow strings to ``int32`` Arrow lists with verified gigatoken or HF."""
    n_rows = len(dataset)
    emit_mask = not config.pack_sequences
    if n_rows == 0:
        cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        fp = hashlib.md5(f"fast_text_empty:{rank_stable_dataset_id(dataset)}:{split_name}".encode()).hexdigest()[:16]
        return carry_cache_key(dataset, Dataset(pa.table(cols), fingerprint=fp), f"fast_text_tok_{split_name}_{fp}")

    if config.text_field not in dataset.column_names:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({n_rows} \u2192 0). The usual cause is a wrong field name (check conversation_field / text_field) or an "
            f"assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )

    workers = resolve_map_num_proc(config.num_proc)
    eos_id = tokenizer.eos_token_id
    add_eos = config.append_eos and eos_id is not None
    truncate = not config.pack_sequences
    cap = max(0, config.max_length - 1 if add_eos else config.max_length) if truncate else None

    logger.info(f"[map operation (tokenizing {split_name})] Main (rank 0)...")
    text_col = _arrow_table(dataset).column(config.text_field)
    is_string_col = pa.types.is_string(text_col.type) or pa.types.is_large_string(text_col.type)
    tables: list[pa.Table] | None = None
    used_native = False
    if is_string_col and isinstance(tokenizer, NativeTextTokenizer) and not tokenizer._mutated:
        native_tbl = encode_text_column_native(
            text_col,
            tokenizer,
            eos_id=eos_id,
            add_eos=add_eos,
            cap=cap,
            emit_mask=emit_mask,
            workers=workers,
        )
        if native_tbl is not None:
            tables = [native_tbl]
            used_native = True
    if tables is None:
        gt = resolve_verified_gigatoken(tokenizer, _sample_nonempty_texts(text_col)) if is_string_col else None
        if gt is not None:
            tables = _encode_text_column_gigatoken(
                text_col, gt, eos_id=eos_id, add_eos=add_eos, cap=cap, emit_mask=emit_mask, workers=workers
            )
        else:
            hf_tok = tokenizer._wrapped if type(tokenizer) is GigatokenTokenizerProxy else tokenizer
            tables = _encode_text_column_hf(
                text_col,
                hf_tok.backend_tokenizer,
                eos_id=eos_id,
                add_eos=add_eos,
                cap=cap,
                emit_mask=emit_mask,
                workers=workers,
            )

    if not tables:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({n_rows} \u2192 0). The usual cause is a wrong field name (check conversation_field / text_field) or an "
            f"assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )

    out_table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    logger.info(f"[map operation (tokenizing {split_name})] Main (rank 0) completed")
    report_rejected_rows(
        n_rows, out_table.num_rows, f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
    )
    tok_name = getattr(tokenizer, "name_or_path", "")
    tok_sig = tokenizer._content_sig if used_native else _tokenizer_content_sig(tokenizer)
    fp_raw = (
        f"fast_text:{rank_stable_dataset_id(dataset)}:{config.text_field}:{tok_name}:{tok_sig}"
        f":{eos_id}:{add_eos}:{cap}:{emit_mask}:{split_name}:{out_table.num_rows}"
    )
    fp = hashlib.md5(fp_raw.encode()).hexdigest()[:16]
    return carry_cache_key(dataset, Dataset(out_table, fingerprint=fp), f"fast_text_tok_{split_name}_{fp}")


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids and attention_mask, plus labels under ``train_on_completions_only``; resolves unset terminators.
    Refuses ``reasoning_effort_field`` under a template that renders no level, as run setup does, since a run training
    the baked rows renders none of them."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.mode != "text" and eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)

    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")
    is_native = isinstance(tokenizer, NativeTextTokenizer) and not tokenizer._mutated
    hf_tok = tokenizer._wrapped if type(tokenizer) is GigatokenTokenizerProxy else tokenizer
    backend = None if is_native else getattr(hf_tok, "backend_tokenizer", None)
    if (
        config.mode == "text"
        and config.tokenizer_backend in ("hf", "gigatoken")
        and not config.train_on_completions_only
        and (is_native or (backend is not None and backend.truncation is None and backend.padding is None))
        and get_global_world_size() <= 1
    ):
        return _tokenize_text_fast(dataset, tokenizer, config, split_name)
    tokenized = coordinated_map(
        dataset,
        _row_processor(config, tokenizer, eos_token_ids),
        desc=f"tokenizing {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
        remove_columns=list(dataset.column_names),
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="tokenization",
        cause=(
            "a wrong field name (check conversation_field / text_field) or an "
            "assistant_message_template that does not match the rendered assistant turn"
        ),
        context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized


def _vision_columns(result: Any) -> dict[str, Any]:
    """Stored form: float16 ``pixel_values`` bytes with their shape, the patch grid as a list."""
    columns = {}
    if "pixel_values" in result:
        pixel_values = result["pixel_values"]
        if hasattr(pixel_values, "numpy"):
            pixel_values = pixel_values.numpy()
        columns["pixel_values"] = pixel_values.astype("float16").tobytes()
        columns["pixel_values_shape"] = list(pixel_values.shape)
    for column in VLM_GRID_COLUMNS:
        if column in result:
            grid = result[column]
            if hasattr(grid, "numpy"):
                grid = grid.numpy()
            columns[column] = grid.tolist() if hasattr(grid, "tolist") else grid
    return columns


def _vlm_labels(
    input_ids: list[int],
    attention_mask: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> list[int]:
    if config.train_on_completions_only:
        return _completion_only_labels(
            input_ids,
            tokenizer,
            config.assistant_message_template,
            response_token_ids,
            extra_ignore_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
    # The runtime builder, given the row's all-ones mask so its pad-value fallback cannot erase a real EOS at pad==eos.
    return build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tokenizer,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()


def tokenize_vlm_row(
    example: dict[str, Any],
    *,
    config: PreprocessingConfig,
    processor: Any,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> dict[str, Any]:
    """Through the runtime VLM path's own builder and renderer, so it tokenizes as an untouched run renders it, its
    last assistant turn closed against ``eos_token_ids`` alike. An empty, over-length or bad-data row becomes the
    all-None row, Arrow-safe because the map pins ``VLM_OUTPUT_FEATURES``. A media part no collator feeds raises
    instead: dropping it would leave an artifact looking whole with those rows gone."""
    reject_unsupported_media_parts(example.get(config.conversation_field), "A row of this VLM bake")
    try:
        raw_conversation = resolve_json_value(example.get(config.conversation_field))
        if not raw_conversation:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        history, images = build_vlm_history(
            raw_conversation,
            example.get(config.images_field) if config.images_field else None,
            system_prompt=config.system_prompt,
            model_supports_system_role=config.model_supports_system_role,
        )
        # No truncation: cutting expanded image placeholders desyncs text from vision.
        text = render_vlm_training_text(processor, tokenizer, history, eos_token_ids)
        result = run_vlm_processor(processor, [text], [images], padding=False, truncation=False)
        # Text-only rows may drop such extras, being derivable from input_ids alone.
        unsupported = set(result) - set(VLM_OUTPUT_FEATURES)
        if unsupported and images:
            raise NotImplementedError(
                f"Processor emitted vision keys {sorted(unsupported)} the preprocessed VLM schema "
                "cannot store — train this model family through the runtime VLM path instead."
            )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        input_ids = input_ids[0] if input_ids.dim() == 2 else input_ids
        attention_mask = attention_mask[0] if attention_mask.dim() == 2 else attention_mask
        if input_ids.shape[0] > config.max_length:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        output = {
            **dict.fromkeys(VLM_OUTPUT_FEATURES),
            **_vision_columns(result),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        }
        output["labels"] = _vlm_labels(
            output["input_ids"],
            output["attention_mask"],
            tokenizer=tokenizer,
            config=config,
            response_token_ids=response_token_ids,
            image_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
        return output
    except _VLM_ROW_DATA_ERRORS as e:
        logger.warning(f"Dropping VLM example ({type(e).__name__}: {e})")
        return dict.fromkeys(VLM_OUTPUT_FEATURES)


def tokenize_vlm_dataset(
    dataset: Dataset,
    processor: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids with expanded placeholders, attention_mask, labels, fp16 ``pixel_values`` and their patch grid;
    resolves unset terminators."""
    unrendered = [knob for knob in (*TEMPLATE_COLUMN_KNOBS, "interleaved_thinking") if getattr(config, knob)]
    if unrendered:
        raise NotImplementedError(
            f"VLM offline preprocessing does not render {unrendered} — the preprocessed tokenization would silently "
            f"diverge from the runtime render. Train these datasets through the runtime VLM path instead."
        )
    logger.info(f"Tokenizing VLM {split_name} split ({len(dataset)} examples)...")

    processor = install_processor_backend(processor, config.tokenizer_backend)
    tokenizer = resolve_tokenizer(processor)
    if eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)
    tokenize_row = functools.partial(
        tokenize_vlm_row,
        config=config,
        processor=processor,
        tokenizer=tokenizer,
        response_token_ids=(
            tokenize_response_template(config.assistant_message_template, tokenizer)
            if config.train_on_completions_only
            else None
        ),
        # Read once from the full vocab; sorted so the key does not depend on set order.
        image_token_ids=tuple(sorted(resolve_image_token_ids(tokenizer, processor))),
        eos_token_ids=eos_token_ids,
        span_bounds=(
            resolve_span_bounds(tokenizer, config.assistant_message_template, eos_token_ids, template_owner=processor)
            if config.train_on_completions_only
            else None
        ),
    )
    tokenized = coordinated_map(
        dataset,
        tokenize_row,
        desc=f"tokenizing VLM {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=[col for col in dataset.column_names if col not in VLM_OUTPUT_FEATURES],
        features=VLM_OUTPUT_FEATURES,
        # The key reads ``config`` by type alone, so every field the row reads rides here; the pixel budget lives on
        # the image processor.
        cache_key_extras={
            "max_length": config.max_length,
            "conversation_field": config.conversation_field,
            "system_prompt": config.system_prompt,
            "model_supports_system_role": config.model_supports_system_role,
            "images_field": config.images_field,
            "train_on_completions_only": config.train_on_completions_only,
            "assistant_template": config.assistant_message_template,
            "eos_token_ids": sorted(eos_token_ids),
            "min_pixels": config.min_pixels,
            "max_pixels": config.max_pixels,
        },
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="VLM tokenization",
        cause=(
            "a wrong field name (check conversation_field), a processor that cannot render the "
            "conversations, or an assistant_message_template that does not match the rendered "
            "assistant turn"
        ),
        context=f"VLM tokenization of '{split_name}'",
    )
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized
