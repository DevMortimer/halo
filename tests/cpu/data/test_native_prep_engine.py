"""CPU unit tests for the native C++17 dataset preparation engine and its fallback contracts."""

from __future__ import annotations

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.pipeline.coordinated_map import _fast_pack_bfd
from halo.data.preprocessed import native_engine
from halo.env import env_pinned, fast_text_native_enabled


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
    expected = _fast_pack_bfd(tbl, seq_length=6, on_seq_length_overflow=strategy)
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


def test_native_metaspace_byte_fallback_matches_hf(tmp_path: Path):
    if native_engine.get_native_lib() is None:
        pytest.skip("Native C++17 engine unavailable on this platform")
    import json

    from tokenizers import Tokenizer as HFTokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    samples = [
        "Hello world! Multiple   spaces and\n\nnewlines.",
        "<div> </div> > </foo> hello▁ world",
        "emoji \U0001f525 \U0001f680 CJK 日本語 ctrl \x00\r\n",
        "a <eos> b " + " " * 70 + "end",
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
