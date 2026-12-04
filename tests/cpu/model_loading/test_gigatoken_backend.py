#!/usr/bin/env python3
"""The gigatoken tokenizer backend. Equivalence-probe tests drive a fake backend, so the guard is pinned without the
optional extra."""

import copy
import pickle

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from PIL import Image

from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR, packed_cache_file_name
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source
from halo.distributed.tensor_parallel.hf_plan import is_input_embedding_tp_sharded
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading.tokenizer_backend import (
    TOKENIZER_BACKENDS,
    GigatokenTokenizerProxy,
    install_processor_backend,
    prewarm_gigatoken_from_dir,
    resolve_tokenizer_backend,
    resolve_verified_gigatoken,
)
from halo.model_loading.tokenizer_setup import configure_run_tokenizer
from tests.common.models import PINNED_REVISIONS, QWEN2_5_VL_3B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_processor, load_cached_tokenizer

MODEL_NAME = QWEN3_0_6B
VLM_MODEL_NAME = QWEN2_5_VL_3B
VLM_MODEL_REVISION = PINNED_REVISIONS[QWEN2_5_VL_3B]


class PreprocessingArgsStub:
    pad_token = bos_token = eos_token = chat_template = added_special_tokens = reasoning_effort_field = None
    force_chat_template = False

    def __init__(self, tokenizer_backend: str) -> None:
        self.tokenizer_backend = tokenizer_backend


CONVERSATIONS = [
    [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm doing well, thank you! Ünïcodé 🚀"},
    ],
    [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "2+2 equals 4."},
    ],
]


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="tokenizer_backend"):
        resolve_tokenizer_backend(object(), "typo")


def test_hf_backend_is_passthrough():
    """No wrapping, no probes."""
    sentinel = object()
    assert resolve_tokenizer_backend(sentinel, "hf") is sentinel


def test_vlm_processor_backend_parity():
    """Image pads included, with pixel_values and grid identical."""
    pytest.importorskip("gigatoken")

    processor = load_cached_processor(VLM_MODEL_NAME, revision=VLM_MODEL_REVISION)

    img = Image.fromarray(np.full((64, 64, 3), [100, 150, 200], dtype=np.uint8))
    conv = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color? Ünïcodé 🚀"}]},
        {"role": "assistant", "content": "Blue-ish."},
    ]
    text = processor.apply_chat_template(conv, tokenize=False)
    base = processor(text=[text], images=[img], return_tensors="pt")

    install_processor_backend(processor, "gigatoken")
    swapped = processor(text=[text], images=[img], return_tensors="pt")

    assert swapped["input_ids"].tolist() == base["input_ids"].tolist()
    assert (swapped["pixel_values"] == base["pixel_values"]).all()
    assert swapped["image_grid_thw"].tolist() == base["image_grid_thw"].tolist()


def test_proxy_matches_hf_tokenizer():
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    rendered = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    for text in (rendered, "plain text with numbers 12345", "Ünïcodé — em—dash… 🚀🔥"):
        for add_special_tokens in (False, True):
            expected = tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
            actual = list(proxy(text, add_special_tokens=add_special_tokens)["input_ids"])
            assert actual == expected, f"proxy diverges on {text[:40]!r}"

    expected = tokenizer(rendered, truncation=True, max_length=16)["input_ids"]
    actual = list(proxy(rendered, truncation=True, max_length=16)["input_ids"])
    assert actual == expected, "proxy diverges under truncation"

    # The dataset cache fingerprint reads these off the tokenizer.
    assert proxy.name_or_path == tokenizer.name_or_path
    assert proxy.vocab_size == tokenizer.vocab_size
    assert len(proxy) == len(tokenizer)
    assert proxy.chat_template == tokenizer.chat_template
    assert proxy.eos_token_id == tokenizer.eos_token_id


def test_proxy_pickle_roundtrip():
    """datasets.map workers pickle the processor closure; the Rust backend is dropped and rebuilt lazily."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    restored = pickle.loads(pickle.dumps(proxy))
    text = tokenizer.apply_chat_template(CONVERSATIONS[1], tokenize=False)
    assert list(restored(text)["input_ids"]) == tokenizer(text)["input_ids"]


def test_proxy_transparency():
    """Attribute writes must reach the wrapped tokenizer so its bound methods see them."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    assert isinstance(proxy, type(tokenizer))

    original_side = tokenizer.padding_side
    proxy.padding_side = "left"
    assert tokenizer.padding_side == "left"
    tokenizer.padding_side = original_side

    assert resolve_tokenizer_backend(proxy, "gigatoken") is proxy


def test_configure_run_tokenizer_resolves_backend():
    """The single seam through which every training script gets the proxy."""
    pytest.importorskip("gigatoken")

    tokenizer = load_cached_tokenizer(MODEL_NAME)
    hf_args = PreprocessingArgsStub("hf")
    assert (
        configure_run_tokenizer(hf_args, None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded)
        is tokenizer
    )

    proxy = configure_run_tokenizer(
        PreprocessingArgsStub("gigatoken"), None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded
    )
    assert type(proxy) is GigatokenTokenizerProxy
    text = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    assert list(proxy(text)["input_ids"]) == tokenizer(text)["input_ids"]


@pytest.mark.parametrize("mode", ["chat", "text"])
def test_tokenize_dataset_backend_parity(mode):
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)

    if mode == "chat":
        dataset = Dataset.from_dict({"conversation": CONVERSATIONS})
        # The config default is the training-side "prompt"; this fixture names its column otherwise.
        extra = {"conversation_field": "conversation"}
    else:
        dataset = Dataset.from_dict({"text": ["A raw pretraining document.\n\nWith newlines.", "Another one. 🚀"]})
        extra = {"mode": "text"}

    results = {}
    for backend in TOKENIZER_BACKENDS:
        config = PreprocessingConfig(
            model_name_or_path=MODEL_NAME,
            max_length=512,
            tokenizer_backend=backend,
            **extra,
        )
        tokenized = tokenize_dataset(dataset, tokenizer, config)
        results[backend] = tokenized[:]

    assert results["gigatoken"]["input_ids"] == results["hf"]["input_ids"]
    assert results["gigatoken"] == results["hf"], "the backends baked different columns"


class _FakeGigatoken:
    """``corrupt=None`` is a faithful backend."""

    def __init__(self, corrupt=None):
        self._corrupt = corrupt
        outer = self

        class Tokenizer:
            def __init__(self, hf):
                self._hf = hf

            def as_hf(self):
                def _encode(text, **kwargs):
                    out = dict(self._hf(text, **kwargs))
                    if outer._corrupt is not None:
                        out["input_ids"] = outer._corrupt(list(out["input_ids"]), kwargs)
                    return out

                return _encode

        self.Tokenizer = Tokenizer


def test_a_faithful_backend_is_accepted_without_the_package(monkeypatch):
    """Anti-vacuity: a verifier rejecting everything could not pass both tests."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = tb.resolve_tokenizer_backend(tokenizer, "gigatoken")
    assert type(resolved) is tb.GigatokenTokenizerProxy


def test_a_backend_that_diverges_only_under_truncation_is_rejected(monkeypatch):
    """One token off at the ``max_length`` boundary silently shifts every label in a packed dataset."""
    monkeypatch.setattr(
        tb, "gigatoken", _FakeGigatoken(corrupt=lambda ids, kw: ids[:-1] if kw.get("truncation") and ids else ids)
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


def test_a_backend_that_diverges_on_special_tokens_is_rejected(monkeypatch):
    """Mishandled BOS/EOS shifts every sequence by one token."""
    monkeypatch.setattr(
        tb,
        "gigatoken",
        _FakeGigatoken(corrupt=lambda ids, kw: ([0] + ids) if kw.get("add_special_tokens") else ids),
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


FAST_TEXT_ROWS = [
    "A raw pretraining document.\n\nWith newlines.",
    "Another one. \U0001f680",
    "Third row <custom_99> here.",
]


@pytest.fixture
def caching_enabled():
    was_enabled = datasets.is_caching_enabled()
    datasets.enable_caching()
    yield
    if not was_enabled:
        datasets.disable_caching()


def _text_config(**overrides) -> PreprocessingConfig:
    return PreprocessingConfig(
        model_name_or_path=MODEL_NAME, mode="text", tokenizer_backend="hf", max_length=64, **overrides
    )


def test_fast_text_cache_key_separates_every_input_that_changes_the_rows(tmp_path, caching_enabled):
    """The key feeds ``packed_cache_file_name``: a collision serves one run's packed rows to another."""
    path = tmp_path / "corpus.parquet"
    pq.write_table(pa.table({"text": FAST_TEXT_ROWS, "body": [row[::-1] for row in FAST_TEXT_ROWS]}), path)
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    extended = copy.deepcopy(tokenizer)
    extended.add_tokens(["<custom_99>"])

    variants = {
        "baseline": (tokenizer, _text_config()),
        "other tokenizer": (extended, _text_config()),
        "other text_field": (tokenizer, _text_config(text_field="body")),
        "no eos": (tokenizer, _text_config(append_eos=False)),
        "other max_length": (
            tokenizer,
            PreprocessingConfig(model_name_or_path=MODEL_NAME, mode="text", max_length=32),
        ),
    }
    keys, names = {}, {}
    for label, (variant_tokenizer, config) in variants.items():
        source = load_dataset_from_source(str(path))["train"]
        tokenized = tokenize_dataset(source, variant_tokenizer, config, "train")
        keys[label] = getattr(tokenized, CACHE_KEY_ATTR)
        names[label] = packed_cache_file_name(tokenized, "bfd", 64, "train")

    assert len(set(keys.values())) == len(variants), f"two settings share a cache key: {keys}"
    assert len(set(names.values())) == len(variants), f"two settings share a packed cache file: {names}"


class _CountingGigatoken:
    """Counts constructions, so a bypass is told from a package that is simply absent."""

    def __init__(self):
        self.built = 0
        outer = self

        class Tokenizer:
            def __init__(self, hf):
                outer.built += 1
                raise RuntimeError("counted")

            @staticmethod
            def from_json(raw):
                outer.built += 1
                raise RuntimeError("counted")

        self.Tokenizer = Tokenizer


def test_env_opt_out_bypasses_gigatoken(monkeypatch):
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    counter = _CountingGigatoken()
    monkeypatch.setattr(tb, "gigatoken", counter)

    assert resolve_verified_gigatoken(tokenizer, FAST_TEXT_ROWS) is None
    assert counter.built > 0, "anti-vacuity: with the flag unset the backend is tried"

    counter.built = 0
    monkeypatch.setenv("HALO_FAST_TEXT_GIGATOKEN", "0")
    assert resolve_verified_gigatoken(tokenizer, FAST_TEXT_ROWS) is None
    assert prewarm_gigatoken_from_dir(MODEL_NAME) is None
    assert counter.built == 0, "HALO_FAST_TEXT_GIGATOKEN=0 still built a gigatoken tokenizer"


def test_env_opt_out_tokenizes_on_hf_with_identical_ids(monkeypatch):
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    dataset = Dataset.from_dict({"text": FAST_TEXT_ROWS})
    monkeypatch.setenv("HALO_FAST_TEXT_GIGATOKEN", "0")
    ids = tokenize_dataset(dataset, tokenizer, _text_config(), "train")["input_ids"]
    expected = [
        [*tokenizer(row, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id] for row in FAST_TEXT_ROWS
    ]
    assert [list(row) for row in ids] == expected


def test_in_memory_add_tokens_never_reaches_a_stale_gigatoken(monkeypatch):
    """A tokenizer.json read before ``add_tokens`` knows nothing of the new id; it must lose to HF, not diverge."""
    gigatoken = pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    stale = gigatoken.Tokenizer.from_json(tokenizer.backend_tokenizer.to_str().encode())

    class Handle:
        def get(self):
            return stale

    tb.attach_prewarmed_gigatoken(tokenizer, Handle())
    tokenizer.add_tokens(["<custom_99>"])

    # Sampled rows that miss the new token: only the tokenizer's own added vocabulary can expose the stale build.
    resolved = resolve_verified_gigatoken(tokenizer, FAST_TEXT_ROWS[:2])
    assert resolved is not stale, "a gigatoken built before add_tokens was trusted"
    text = FAST_TEXT_ROWS[-1]
    if resolved is not None:
        assert (
            resolved.encode_batch([text], parallel=False)[0].tolist()
            == tokenizer(text, add_special_tokens=False)["input_ids"]
        )

    dataset = Dataset.from_dict({"text": FAST_TEXT_ROWS})
    ids = tokenize_dataset(dataset, tokenizer, _text_config(), "train")["input_ids"]
    expected = [
        [*tokenizer(row, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id] for row in FAST_TEXT_ROWS
    ]
    assert [list(row) for row in ids] == expected
    assert tokenizer.convert_tokens_to_ids("<custom_99>") in ids[-1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
