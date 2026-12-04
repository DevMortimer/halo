"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args
from weakref import WeakKeyDictionary

from halo.env import fast_text_gigatoken_enabled

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_prewarmed_gigatoken: WeakKeyDictionary[Any, _GigatokenPrewarm] = WeakKeyDictionary()
_verified_gigatoken: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor


class _GigatokenPrewarm:
    """Background ``gigatoken.Tokenizer`` construction overlapped with HF tokenizer and dataset loading."""

    def __init__(self, tokenizer_json: Path) -> None:
        self._done = threading.Event()
        self._result: Any = None
        self._thread = threading.Thread(target=self._build, args=(tokenizer_json,), daemon=True)
        self._thread.start()

    def _build(self, tokenizer_json: Path) -> None:
        try:
            self._result = gigatoken.Tokenizer.from_json(tokenizer_json.read_bytes())
        except Exception:
            self._result = None
        finally:
            self._done.set()

    def get(self) -> Any | None:
        self._done.wait()
        return self._result


def prewarm_gigatoken_from_dir(model_name_or_path: str) -> _GigatokenPrewarm | None:
    """Start parsing a local ``tokenizer.json`` into gigatoken on a background thread, or return None."""
    if gigatoken is None or not model_name_or_path or not fast_text_gigatoken_enabled():
        return None
    tokenizer_json = Path(model_name_or_path) / "tokenizer.json"
    if not tokenizer_json.is_file():
        return None
    return _GigatokenPrewarm(tokenizer_json)


def attach_prewarmed_gigatoken(tokenizer: Any, handle: _GigatokenPrewarm | None) -> None:
    """Associate a prewarm handle with ``tokenizer`` without mutating its attributes or pickle state."""
    if handle is None:
        return
    with contextlib.suppress(TypeError):
        _prewarmed_gigatoken[tokenizer] = handle


def _gigatoken_matches_hf_raw(hf_backend: Any, gt: Any, probes: Sequence[str]) -> bool:
    """Return True iff ``gt.encode_batch`` matches ``hf_backend.encode_batch_fast(..., add_special_tokens=False)``."""
    if not probes:
        return True
    try:
        expected = hf_backend.encode_batch_fast(list(probes), add_special_tokens=False)
        actual = gt.encode_batch(list(probes), parallel=False)
        return all(exp_enc.ids == act_row.tolist() for exp_enc, act_row in zip(expected, actual, strict=True))
    except Exception:
        return False


def _vocabulary_matches(tokenizer: Any, gt: Any) -> bool:
    """A size gap is a token only one side knows."""
    size = getattr(gt, "vocab_size", None)
    return size is None or size == len(tokenizer)


def resolve_verified_gigatoken(
    tokenizer: PreTrainedTokenizer,
    sample_texts: Sequence[str] = (),
) -> Any | None:
    """Return a bit-exact ``gigatoken.Tokenizer`` for raw-text encoding (``add_special_tokens=False``), or None."""
    if gigatoken is None or not fast_text_gigatoken_enabled():
        return None
    if type(tokenizer) is GigatokenTokenizerProxy:
        if tokenizer._compat is None:
            object.__setattr__(tokenizer, "_compat", gigatoken.Tokenizer(tokenizer._wrapped).as_hf())
        gt_proxy = tokenizer._compat.tokenizer
        return gt_proxy if _vocabulary_matches(tokenizer, gt_proxy) else None
    hf_backend = getattr(tokenizer, "backend_tokenizer", None)
    if hf_backend is None:
        return None

    probes = list(_PROBE_TEXTS)
    # Every special and added token: an ``add_tokens`` call in memory is invisible to a tokenizer.json read from disk.
    marked_tokens = list(
        dict.fromkeys(
            [
                *(tok for tok in getattr(tokenizer, "all_special_tokens", ()) if isinstance(tok, str)),
                *getattr(tokenizer, "get_added_vocab", dict)(),
            ]
        )
    )
    if marked_tokens:
        probes.append(" text between ".join(marked_tokens))
    for text in sample_texts:
        if isinstance(text, str) and text:
            probes.append(text)

    cached = _verified_gigatoken.get(tokenizer)
    if cached is not None:
        # The cache outlives the verification: re-check what a later ``add_tokens`` can change.
        if _vocabulary_matches(tokenizer, cached) and _gigatoken_matches_hf_raw(hf_backend, cached, probes):
            return cached
        return None

    candidates: list[Any] = []
    handle = _prewarmed_gigatoken.get(tokenizer)
    if handle is not None:
        prewarmed = handle.get()
        if prewarmed is not None:
            candidates.append(prewarmed)
    if not candidates:
        name_or_path = getattr(tokenizer, "name_or_path", "")
        tj = Path(name_or_path) / "tokenizer.json" if name_or_path else None
        if tj is not None and tj.is_file():
            with contextlib.suppress(Exception):
                candidates.append(gigatoken.Tokenizer.from_json(tj.read_bytes()))
    for gt in candidates:
        if _vocabulary_matches(tokenizer, gt) and _gigatoken_matches_hf_raw(hf_backend, gt, probes):
            with contextlib.suppress(TypeError):
                _verified_gigatoken[tokenizer] = gt
            return gt

    try:
        gt_live = gigatoken.Tokenizer(tokenizer)
    except Exception:
        return None
    if _vocabulary_matches(tokenizer, gt_live) and _gigatoken_matches_hf_raw(hf_backend, gt_live, probes):
        with contextlib.suppress(TypeError):
            _verified_gigatoken[tokenizer] = gt_live
        return gt_live
    return None
