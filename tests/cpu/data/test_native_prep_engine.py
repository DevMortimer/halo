"""CPU unit tests for the native C++17 dataset preparation engine and its fallback contracts."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, load_from_disk
from tokenizers import Regex, decoders, models, normalizers, pre_tokenizers, trainers
from tokenizers import Tokenizer as HFTokenizer
from trl.data_utils import _pack_bfd

from halo.data.preprocessed import native_engine
from halo.env import env_pinned, fast_text_native_enabled

_BYTELEVEL_REGEXES = {
    "qwen23": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        False,
    ),
    "qwen23_nfc": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        True,
    ),
    "tekken": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        False,
    ),
    "o200k": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        False,
    ),
}


def test_fast_text_native_env_opt_out():
    with env_pinned("HALO_FAST_TEXT_NATIVE", "0"):
        assert fast_text_native_enabled() is False
        assert native_engine.get_native_lib() is None
    with env_pinned("HALO_FAST_TEXT_NATIVE", "1"):
        assert fast_text_native_enabled() is True


def test_native_parquet_matches_pyarrow(tmp_path: Path):
    if native_engine.get_native_lib() is None:
        pytest.skip("Native C++17 engine unavailable on this platform")
    for compression in ("SNAPPY", "NONE"):
        path = tmp_path / f"sample_{compression.lower()}.parquet"
        tbl = pa.table(
            {
                "id": [f"doc-{i}" for i in range(512)],
                "text": [
                    None if i % 17 == 0 else ("" if i % 23 == 0 else f"Hello world {i} " * (i % 7 + 1))
                    for i in range(512)
                ],
            }
        )
        pq.write_table(tbl, path, compression=compression)
        native_tbl = native_engine.load_native_parquet_table(str(path), num_threads=2)
        assert native_tbl is not None
        expected = pq.read_table(path)
        assert native_tbl.column_names == expected.column_names
        for col in expected.column_names:
            assert native_tbl.column(col).to_pylist() == expected.column(col).to_pylist()


@pytest.mark.parametrize("strategy,split_overflow", [("truncate", False), ("split", True)])
def test_native_bfd_pack_matches_python_bfd(strategy: str, split_overflow: bool):
    if native_engine.get_native_lib() is None:
        pytest.skip("Native C++17 engine unavailable on this platform")
    rows_a = [[1, 2, 3], [], [4, 5, 6, 7, 8, 9, 10], [11, 12], [13, 14, 15, 16, 17]]
    rows_b = [[20, 21, 22, 23], [24], [25, 26, 27, 28, 29, 30, 31, 32, 33], [34, 35]]
    chunked = pa.chunked_array(
        [pa.array(rows_a, type=pa.list_(pa.int32())), pa.array(rows_b, type=pa.list_(pa.int32()))]
    )
    tbl = pa.table({"input_ids": chunked})
    expected = _pack_bfd(tbl, seq_length=6, on_seq_length_overflow=strategy)
    actual = native_engine.pack_bfd_native(
        tbl, seq_length=6, split_overflow=split_overflow, batch_rows=1000, workers=2
    )
    assert actual is not None
    assert actual.column("input_ids").to_pylist() == expected.column("input_ids").to_pylist()
    assert actual.column("seq_lengths").to_pylist() == expected.column("seq_lengths").to_pylist()


def test_write_dataset_dict_direct_roundtrip(tmp_path: Path):
    tbl = pa.table(
        {
            "input_ids": pa.array([[1, 2, 3], [4, 5]], type=pa.list_(pa.int32())),
            "seq_lengths": pa.array([[2, 1], [2]], type=pa.list_(pa.int32())),
        }
    )
    ds = Dataset(tbl, fingerprint="abcd1234abcd1234")
    out_dir = tmp_path / "direct_out"
    native_engine.write_dataset_dict_direct({"train": ds}, str(out_dir))
    reloaded = load_from_disk(str(out_dir))
    assert isinstance(reloaded, DatasetDict)
    assert list(reloaded.keys()) == ["train"]
    assert reloaded["train"]["input_ids"] == [[1, 2, 3], [4, 5]]
    assert reloaded["train"]["seq_lengths"] == [[2, 1], [2]]
    assert os.path.isfile(out_dir / "dataset_dict.json")
    assert os.path.isfile(out_dir / "train" / "state.json")
    assert os.path.isfile(out_dir / "train" / "dataset_info.json")


def test_write_dataset_dict_direct_shards_keep_row_order(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(native_engine, "_WRITE_SHARD_BYTES", 64)
    rows = [[i, i + 1] for i in range(40)]
    tbl = pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})
    out_dir = tmp_path / "sharded_out"
    native_engine.write_dataset_dict_direct({"train": Dataset(tbl, fingerprint="abcd1234abcd1234")}, str(out_dir))
    shards = sorted(name for name in os.listdir(out_dir / "train") if name.endswith(".arrow"))
    assert len(shards) > 1
    assert load_from_disk(str(out_dir))["train"]["input_ids"] == rows


def test_native_tokenizer_proxy_lazy_materialization():
    class _DummyHF:
        def __init__(self) -> None:
            self.backend_tokenizer = object()
            self.eos_token = "<eos>"
            self.eos_token_id = 2
            self.pad_token = "<eos>"
            self.bos_token = "<bos>"
            self.chat_template = None
            self.added: list[str] = []

        def __len__(self) -> int:
            return 100 + len(self.added)

        def add_tokens(self, toks):
            self.added.extend(toks)
            return len(toks)

    calls = 0

    def _loader():
        nonlocal calls
        calls += 1
        return _DummyHF()

    tok = native_engine.NativeTextTokenizer(
        lib=None,  # type: ignore[arg-type]
        handle=0,
        model_dir="/tmp/dummy",
        vocab_size=100,
        content_sig="0123456789abcdef",
        eos_token="<eos>",
        eos_token_id=2,
        pad_token="<eos>",
        bos_token="<bos>",
        fallback_loader=_loader,
    )
    assert len(tok) == 100
    assert tok.eos_token == "<eos>"
    assert tok.eos_token_id == 2
    assert calls == 0

    assert tok.add_tokens(["<new>"]) == 1
    assert calls == 1
    assert tok._mutated is True
    assert len(tok) == 101
    assert tok.backend_tokenizer is not None
    assert calls == 1


def test_native_prebuilt_manifest_zero_write_no_gxx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prep_dir = Path(native_engine.__file__).resolve().parent
    manifest_path = prep_dir / "NATIVE_BUILD_MANIFEST.json"
    cpp_path = prep_dir / "native_engine.cpp"
    so_path = prep_dir / "halo_native_prep_linux_x86_64.so"
    assert manifest_path.is_file()
    assert so_path.is_file()
    assert so_path.stat().st_size < 1_000_000
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == hashlib.sha256(cpp_path.read_bytes()).hexdigest()
    assert manifest["binary_sha256"] == hashlib.sha256(so_path.read_bytes()).hexdigest()
    py_src = Path(native_engine.__file__).read_text(encoding="utf-8")
    assert "HF_HOME" not in py_src
    assert "-march=native" not in py_src
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        pytest.skip("Prebuilt Linux x86_64 .so load check runs on Linux x86_64")
    empty_tmp = tmp_path / "empty_tmp"
    empty_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(empty_tmp))
    monkeypatch.setattr(shutil, "which", lambda *_args, **_kw: None)
    monkeypatch.setattr(native_engine, "_native_lib", None)
    monkeypatch.setattr(native_engine, "_native_init_attempted", False)
    t0 = time.perf_counter()
    lib = native_engine.get_native_lib()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert lib is not None
    assert elapsed_ms < 50.0
    assert list(empty_tmp.iterdir()) == []


@pytest.mark.parametrize("family", ["qwen23", "qwen23_nfc", "tekken", "o200k"])
def test_native_bytelevel_bpe_matches_hf(tmp_path: Path, family: str):
    if native_engine.get_native_lib() is None:
        pytest.skip("Native C++17 engine unavailable on this platform")
    pattern, use_nfc = _BYTELEVEL_REGEXES[family]
    samples = [
        "Hello, world! I've got 12345 tokens and   multiple spaces.\n\nNew line!",
        "def foo(x: int) -> str:\n    return f'val={x}/2'\n",
        "emoji \U0001f525 \U0001f680 CJK 日本語 accents café naïve",
        "a <eos> b " + " " * 70 + "end",
    ]
    tok = HFTokenizer(models.BPE())
    if use_nfc:
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel(add_prefix_space=True, trim_offsets=True, use_regex=True)
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<pad>", "<eos>", "<bos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(samples * 10, trainer)
    (tmp_path / "tokenizer.json").write_text(tok.to_str(), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<eos>", "pad_token": "<pad>", "bos_token": "<bos>"}), encoding="utf-8"
    )
    native_tok = native_engine.load_native_text_tokenizer(str(tmp_path), lambda: pytest.fail("unexpected fallback"))
    assert native_tok is not None
    ref = HFTokenizer.from_file(str(tmp_path / "tokenizer.json"))
    assert len(native_tok) == ref.get_vocab_size()
    assert native_tok.eos_token_id == ref.token_to_id("<eos>")

    def encode(rows):
        return native_engine.encode_text_column_native(
            pa.chunked_array([rows if isinstance(rows, pa.Array) else pa.array(rows, type=pa.string())]),
            native_tok,
            eos_id=native_tok.eos_token_id,
            add_eos=True,
            cap=None,
            emit_mask=False,
            workers=2,
        )

    out = encode(samples)
    assert out is not None
    got = out.column("input_ids").to_pylist()
    want = [e.ids + [native_tok.eos_token_id] for e in ref.encode_batch(samples, add_special_tokens=False)]
    assert got == want
    if use_nfc:  # one non-NFC window deep inside a long row defers the batch; unsafe-but-NFC characters do not
        filler = "plain text " * 400
        assert encode([filler + "e\u0301" + filler]) is None
        assert encode([filler + "\u1100\u1161" + filler]) is None
        assert encode(["\u0301" + filler, filler + "\u00e9 \uac00 " + filler]) is not None
        raw = b"plain words " * 20 + b"cafe\xcc\x81\xff\xfe broken"  # malformed UTF-8 beside an NFC-unsafe character
        offsets = pa.py_buffer(np.array([0, len(raw)], dtype=np.int32).tobytes())
        assert encode(pa.Array.from_buffers(pa.string(), 1, [None, offsets, pa.py_buffer(raw)])) is None


def test_native_metaspace_byte_fallback_matches_hf(tmp_path: Path):
    if native_engine.get_native_lib() is None:
        pytest.skip("Native C++17 engine unavailable on this platform")

    samples = [
        "Hello world! Multiple   spaces and\n\nnewlines.",
        "<div> </div> > </foo> hello▁ world",
        "emoji \U0001f525 \U0001f680 CJK 日本語 ctrl \x00\r\n",
        "a <eos> b " + " " * 70 + "end",
        "alpha,beta;gamma.(delta)[x]{y} a1b22c333 caf\u00e9,na\u00efve;\u03b1,\u03b2.\u65e5\u672c,\u8a9e",
        "a,b;" * 4000,
    ]
    tok = HFTokenizer(models.BPE(unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<pad>", "<eos>", "<bos>", "<unk>"],
        initial_alphabet=["▁", "\n", "a", "e", "o", "r", "t"],
        show_progress=False,
    )
    tok.train_from_iterator(samples[:1] * 20, trainer)
    raw = json.loads(tok.to_str())
    vocab = raw["model"]["vocab"]
    for b in range(256):
        bt = f"<0x{b:02X}>"
        if bt not in vocab:
            vocab[bt] = len(vocab)
    (tmp_path / "tokenizer.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<eos>", "pad_token": "<pad>", "bos_token": "<bos>"}), encoding="utf-8"
    )
    native_tok = native_engine.load_native_text_tokenizer(str(tmp_path), lambda: pytest.fail("unexpected fallback"))
    assert native_tok is not None
    ref = HFTokenizer.from_file(str(tmp_path / "tokenizer.json"))
    assert len(native_tok) == ref.get_vocab_size()
    assert native_tok.eos_token_id == ref.token_to_id("<eos>")
    out = native_engine.encode_text_column_native(
        pa.chunked_array([pa.array(samples, type=pa.string())]),
        native_tok,
        eos_id=native_tok.eos_token_id,
        add_eos=True,
        cap=None,
        emit_mask=False,
        workers=2,
    )
    assert out is not None
    got = out.column("input_ids").to_pylist()
    want = [e.ids + [native_tok.eos_token_id] for e in ref.encode_batch(samples, add_special_tokens=False)]
    assert got == want



def test_pinned_thread_limit_clamps_cgroup_v2_cpu_max(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HASTEGA_THREADS", raising=False)
    monkeypatch.setattr(native_engine, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(native_engine, "_PROC_SELF_CGROUP", tmp_path / "missing_cgroup")
    monkeypatch.setattr(native_engine.os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False)
    (tmp_path / "cpu.max").write_text("1600000 100000\n", encoding="utf-8")
    assert native_engine._cgroup_cpu_limit() == 16
    assert native_engine._pinned_thread_limit(None) == 16
    assert native_engine._pinned_thread_limit(64) == 16
    assert native_engine._pinned_thread_limit(8) == 8
    (tmp_path / "cpu.max").write_text("50000 100000\n", encoding="utf-8")
    assert native_engine._pinned_thread_limit(None) == 1
    (tmp_path / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    assert native_engine._pinned_thread_limit(None) == 64


def test_pinned_thread_limit_walks_nested_v2_and_v1_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HASTEGA_THREADS", raising=False)
    monkeypatch.setattr(native_engine, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(native_engine.os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False)
    parent = tmp_path / "kubepods"
    leaf = parent / "pod1"
    leaf.mkdir(parents=True)
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/kubepods/pod1\n", encoding="utf-8")
    monkeypatch.setattr(native_engine, "_PROC_SELF_CGROUP", proc_cg)
    (parent / "cpu.max").write_text("1600000 100000\n", encoding="utf-8")
    (leaf / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    assert native_engine._pinned_thread_limit(None) == 16
    (leaf / "cpu.max").write_text("600000 100000\n", encoding="utf-8")
    assert native_engine._pinned_thread_limit(None) == 6
    v1_root = tmp_path / "v1"
    v1_cpu = v1_root / "cpu"
    v1_cpu.mkdir(parents=True)
    monkeypatch.setattr(native_engine, "_CGROUP_ROOT", v1_root)
    monkeypatch.setattr(native_engine, "_PROC_SELF_CGROUP", v1_root / "missing")
    (v1_cpu / "cpu.cfs_quota_us").write_text("1600000\n", encoding="utf-8")
    (v1_cpu / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    assert native_engine._pinned_thread_limit(None) == 16
    monkeypatch.setenv("HASTEGA_THREADS", "10")
    assert native_engine._pinned_thread_limit(None) == 10
    assert native_engine._pinned_thread_limit(6) == 6

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
