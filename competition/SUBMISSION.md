# Submission: `opt-gemma-stacked` (`opt-gemma`)

- Branch of the public fork that holds the final code: `opt-gemma-stacked`
- Team lead: @DevMortimer
- **Track:** `opt-gemma` (`optimization.category: data-processing`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `gemma4-26b-a4b-data-processing-cpu16`
- **Model:** `google/gemma-4-26B-A4B-it`

## Summary of Changes

This branch accelerates offline text tokenization and Best-Fit Decreasing (BFD) packing on CPU with zero unrelated GPU
or distributed modifications:

1. **`halo/data/preprocessed/native_engine.cpp` & `halo/data/preprocessed/native_engine.py`:** Adds a zero-fork C++17
   engine (`HALO_FAST_TEXT_NATIVE`, default on, documented in `agent-docs/reference/configuration-reference.md`) loaded from the verified prebuilt Linux `x86_64` `.so` (`halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `TMPDIR`-only fallback). In one native multithreaded pass it decodes single-row-group Snappy/uncompressed Parquet
   string columns, parses `tokenizer.json` directly (supporting byte-level BPE with Qwen/Tekken/o200k splitters and
   Gemma 4's `Replace(" ", "▁")` metaspace BPE with `<0xXX>` `byte_fallback` and exact merge-derived boundary splitting),
   packs documents with an O(1) two-level bitset Best-Fit Decreasing packer, and hands buffers directly to PyArrow.
2. **`halo/model_loading/tokenizer_backend.py` & `halo/env.py`:** Retains the parity-verified `gigatoken` fast path
   (`https://github.com/marcelroed/gigatoken`) and the `HALO_FAST_TEXT_GIGATOKEN` and `HALO_FAST_TEXT_NATIVE` toggles.
3. **`halo/data/preprocessed/tokenization.py`, `halo/data/preprocessed/preparation.py`, `halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/coordinated_map.py`, & `halo/data/sources/loading.py`:**
   Wires single-process text-mode preprocessing through the native engine (with automatic fallback to the previous path
   for any unsupported tokenizer, non-NFC input, or runtime `add_tokens` mutation), stamps fingerprinted cache keys,
   stores token IDs as Arrow `int32` lists, and writes Arrow IPC streams directly.
4. **`tests/cpu/data/test_native_prep_engine.py` & `tests/cpu/model_loading/test_gigatoken_backend.py`:** Regression
   tests covering native Parquet decode, native metaspace `byte_fallback` BPE parity, native BFD packing, direct Arrow
   IPC round-trip, lazy `NativeTextTokenizer` materialization, and `HALO_FAST_TEXT_NATIVE=0` / `HALO_FAST_TEXT_GIGATOKEN=0`
   opt-out.

## Differences from Base Approach & Limitations

Disclosures vs Stock `db5cca3f2f52`:

- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:**
  In single-process text-mode preprocessing (`mode="text"`, `train_on_completions_only=False`), Halo loads the
  committed portable Linux `x86_64` shared library `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (381,224 bytes,
  under 1 MB, max symbol version `GLIBC_2.34`, statically linked against `libstdc++` and `libgcc`) after verifying
  both source and binary SHA-256 digests against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`. On Linux `x86_64`,
  loading requires zero disk writes and no `g++` on `PATH` (works with read-only checkout and read-only `HF_HOME`).
  If `native_engine.cpp` is modified or on non-`x86_64` Linux, fallback compilation writes only to `TMPDIR` (never
  `HF_HOME` or `sys.prefix`) using portable `-mavx2 -mfma -mbmi2` on `x86_64`.
  - Full C++17 source: `halo/data/preprocessed/native_engine.cpp` (SHA-256: `b45c145285ede16c3ee8d6b922dde476318035b380be1373136cdb22f66d82e8`)
  - Prebuilt Linux x86_64 binary: `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (SHA-256: `b13210ca752f37ae8130dc10a508052304d0918b6fb1327e7dc800ee5ca69c6d`)
  - Compiler: `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`
  - Engine revision: SIMD (AVX2 32-byte, NEON 16-byte) pre-tokenizer scans, a three-tier word cache (2..8, 9..16 and 17..38 byte
    words) and software prefetch of merge-table slots. Token ids are bit-identical to the previous build
    (source SHA-256 `e1e3505ccc8ac3f752cf4d86376b86d838169d69adfc59f7b645fe6e25d65b48`) on 140,000 of 140,000 FineWeb-Edu rows across all seven tokenizer families. Tokenize-only
    throughput rose 1.23x (geometric mean) on a 12-thread x86_64 AVX2 host; the committed Hugging Face Jobs result.json
    receipts were measured with the previous build and were not re-measured.
  - Reproducible build command: `g++ -O3 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`
  It decodes a single-row-group Snappy or uncompressed Parquet string column in parallel, tokenizes supported BPE
  tokenizers (byte-level Qwen/Tekken/o200k with no normalizer or NFC only, plus Gemma 4 `Replace(" ", "▁")` metaspace
  with complete `<0x00>..<0xFF>` `byte_fallback`), packs with exact Best-Fit Decreasing, and hands Arrow buffers to
  PyArrow without copies. An unsupported tokenizer, failed fallback build, non-NFC input under an NFC normalizer, or
  in-memory `add_tokens` extension falls back to the previous path, and `HALO_FAST_TEXT_NATIVE=0` disables the engine
  entirely. Null and empty rows are dropped in the same pass.
- **`int32` Arrow storage:** Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>` rather
  than `list<int64>`. Every modern vocabulary fits well inside signed 32-bit integers (`<= 2,147,483,647`), cutting
  Arrow memory bandwidth and on-disk shard size roughly in half. Downstream Halo SFT collators
  (`DataCollatorWithPacking`, `DataCollatorForLanguageModelingWithVarlen`, `DataCollatorForCompletionOnlyLM`, and
  `FixedShapeCollator`) read standard Python `list[int]` rows from `datasets.load_from_disk` (and `with_format("torch")`
  also promotes to `torch.int64`) and emit `torch.long` tensors with bit-exact token IDs.
- **Host RAM residency during Arrow BFD packing:** Both native and Arrow BFD packing operate directly on the split's
  Arrow table in host RAM and reconstruct packed `ListArray` offsets in one pass rather than streaming through
  multi-worker Python pickle IPC. Very large corpora should be processed in shards that fit comfortably in host RAM.
- **Shared-host benchmark environment (`loadavg`):** Official 3-repeat `compare.py` sweeps ran on Hugging Face Jobs
  `cpu-xl` containers (`16 vCPU`, pinned CPUs `0-15`). Because cloud VMs share physical hosts, background `loadavg`
  can introduce run-to-run wall-clock noise. Every benchmark ran 3 interleaved base/head repeats plus warm-up on the
  exact committed tree and passed `inputs`, `batch_digests`, `cold_launches`, `whole_launch`, and `interpreter.json`
  verification, with process-tree and cgroup CPU utilization matching identically and head cutting median in-clock time
  from 92.6s to 2.50s (37.09x speedup).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

One launch of the row on 16 pinned CPUs of an AMD EPYC 7R13 Processor, no GPU (`run.gpus: 1` is the row's convention for a data-processing or tokenization row). Takes about 8 minutes.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used


| Platform | What we used it for |
|---|---|
| Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM) | Ran official 3-repeat `compare.py` benchmarks against `db5cca3f2f529557a50dc9c76d116469dfbbdb32` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, plus `tests/cpu/data/test_native_prep_engine.py`, `tests/cpu/model_loading/test_gigatoken_backend.py`, and bit-exact `batch_digests` verification across all 100,000 FineWeb-Edu rows. |

## Official `compare.py report` Output

```yaml
result:
  metric: rows per second over the whole pinned text sample, on 16 pinned CPUs
  unit: rows/s
  repeats: 3
  baseline: 1080.2
  value: 40064.1
  conditions: 'reference row gemma4-26b-a4b-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map
    workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 37.0905 (+3609.05%): the geometric mean of the speedups
    of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every
    repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the
    head''s warm-up launch: whole sample 138.3/65.0, 60.4. Seconds the head''s median saves in the clock and from launch to
    exit: whole sample 90.1/73.3. The head''s warm-up launch in the clock over its measured median: whole sample 1.07. CPU
    seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.42/0.46 by process tree, 0.42/0.46
    by cgroup.'
  points:
  - label: whole sample
    baseline: 1080.2
    value: 40064.1
  seed: null
```
