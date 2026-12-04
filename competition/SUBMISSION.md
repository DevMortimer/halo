# Submission: `opt-hf-qwen3-stacked` (`opt-hf`)

- Branch of the public fork that holds the final code: `opt-hf-qwen3-stacked`
- Team lead: @DevMortimer
- **Track:** `opt-hf`
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `qwen3-4b-offline-grpo-1gpu`
- **Model:** `Qwen/Qwen3-4B-Instruct-2507`

## Summary of Changes

This branch stacks two independent layers on one Halo tree. The GPU layer speeds up the offline GRPO training loop.
The CPU layer, Hastega v3 (a zero-`g++` C++17 SIMD preparation engine), speeds up text tokenization and Best-Fit
Decreasing (BFD) packing. Each layer has its own off switch and neither changes what the other computes.

**GPU layer, offline GRPO training loop:**

1. **`halo/optimizers/adamw_bf16.py`:** The multi-tensor `AdamWBF16` launch, previously limited to B200 and B300, now
   also runs on compute capability 9.0 (H100, H200) and 12.0 (RTX PRO 6000 Blackwell). One launch steps up to 256
   tensors, so the 398 parameter tensors of a full Qwen3-4B fine-tune take 2 launches per optimizer step instead of 398.
   Under bf16 with a default `optim`, `AdamWBF16` is selected automatically. Test:
   `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py`.
2. **`halo/trainers/grpo/offline/trainer.py` (`_fast_packed_per_token_logps`):** Packs the non-pad tokens through the
   backbone and scores only real completion tokens with fused Liger cross-entropy (checkpointed chunks of 2,048 tokens),
   instead of materializing full logits for `selective_log_softmax`. Toggle `HALO_FAST_OFFLINE_GRPO` (documented in
   `agent-docs/reference/configuration-reference.md`).

**CPU layer, data preparation (Hastega v3):**

3. **`halo/model_loading/tokenizer_backend.py` & `halo/env.py`:** Adds a parity-verified `gigatoken` fast path
   (`https://github.com/marcelroed/gigatoken`) and the `HALO_FAST_TEXT_GIGATOKEN` toggle (documented in
   `agent-docs/reference/configuration-reference.md`).
4. **`halo/data/preprocessed/tokenization.py` & `halo/data/preprocessed/prepare_dataset_tool.py`:** Streams Arrow
   UTF-8 buffers zero-copy into the verified BPE encoder, avoids redundant per-row Python object creation, stamps
   fingerprinted cache keys covering tokenizer content hash, `text_field`, EOS handling, `max_length`, and row count,
   and stores token IDs as Arrow `int32` lists.
5. **`halo/data/pipeline/coordinated_map.py` & `halo/data/sources/loading.py`:** Vectorizes BFD bin packing directly
   on PyArrow list columns (`_fast_pack_bfd`) and skips redundant map overhead when already materialized in Arrow.
6. **Hastega v3: `halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json` & `native_engine.py`:** The unified 7-family native C++17 engine, verified prebuilt Linux `x86_64` `.so` (< 1 MB), manifest, and
   `ctypes` loader, switched by `HALO_FAST_TEXT_NATIVE` (documented in `agent-docs/reference/configuration-reference.md`),
   wired in through `halo/data/preprocessed/tokenization.py`, `prepare_dataset_tool.py`, `preparation.py` and
   `halo/data/pipeline/coordinated_map.py`, with `tests/cpu/data/test_native_prep_engine.py`.
7. **`tests/cpu/model_loading/test_gigatoken_backend.py`:** Regression tests covering live parity verification,
   in-memory `add_tokens` rejection, cache-key fingerprinting, and `HALO_FAST_TEXT_GIGATOKEN=0` opt-out.

## Differences from Base Approach & Limitations

Disclosures vs Stock `db5cca3f2f52`:

- **GPU layer (`HALO_FAST_OFFLINE_GRPO`, default on, and the multi-tensor `AdamWBF16` launch):** Packed completion scoring
  replaces full-logits scoring only for CUDA tensors, and returns to the stock path under tensor parallelism, for heads
  with adapters, a logit scale, a softcap or a vocabulary transform, when a completion term or candidate ids are armed, and
  for models whose packing isolation is not measured. The row's own `compare.py` checks judge the result against the base.
  No GPU speedup figure is stated here beyond the official sweep of the Reference row above.
- **CPU receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of
  the CPU layer (row `qwen3-4b-tokenization-cpu16`, gain 99.2929, 1,505,305.2 to 149,466,049.3 text-tokens/s). It stays
  in the tree when `benchmarks/result.json` records a different row.
- **Automatic `gigatoken` upgrade (`tokenizer_backend="hf"`):** In text-mode preprocessing (`mode="text"`,
  `train_on_completions_only=False`), when `HALO_FAST_TEXT_GIGATOKEN` is not set to `0`, Halo loads a `gigatoken`
  instance from the tokenizer's files and verifies exact token-ID parity against the HF tokenizer across a fixed
  multilingual/code/punctuation probe plus every special and added token, and asserts exact vocabulary-size equality
  with `len(tokenizer)`. Any mismatch, unsupported tokenizer type, or in-memory `add_tokens` extension falls back
  automatically to the stock Hugging Face `tokenizers` Rust backend. Setting `HALO_FAST_TEXT_GIGATOKEN=0` disables
  the fast path and background loader entirely.
- **Hastega v3 native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:**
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
- **Host RAM residency during Arrow BFD packing:** `_fast_pack_bfd` operates directly on the split's Arrow table in
  host RAM and reconstructs packed `ListArray` offsets in one pass rather than streaming through multi-worker Python
  pickle IPC. Very large corpora should be processed in shards that fit comfortably in host RAM.
- **Shared-host benchmark environment (`loadavg`):** Official 3-repeat `compare.py` sweeps ran on Hugging Face Jobs
  `cpu-xl` containers (`16 vCPU`, pinned CPUs `0-15`). Because cloud VMs share physical hosts, background `loadavg`
  can introduce run-to-run wall-clock noise. Every benchmark ran 3 interleaved base/head repeats plus warm-up on the
  exact committed tree and passed `inputs`, `batch_digests`, `cold_launches`, `whole_launch`, and `interpreter.json`
  verification, with process-tree and cgroup CPU utilization matching identically and head cutting total CPU-seconds
  by more than 20x.

## Result

Official complete `compare.py` sweep of `qwen3-4b-offline-grpo-1gpu`: 2/2 points (2/2 unique points fit on both sides), 3 interleaved repeats per side, 0 failed checks (0 `loss_band` violations), gain 1.005 (geometric mean of the speedups). Measured on Modal (`NVIDIA H200`), head `c2e6e44f3b0e1129aec0c1ba92aec35a3f7a3ce1`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Files: `benchmarks/result.json`, `artifacts/opt_gpu/qwen3-4b-offline-grpo-1gpu/report.txt`. CPU layer receipt, kept unchanged: `benchmarks/hastega_cpu_result.json` (row `qwen3-4b-tokenization-cpu16`, gain 99.2929).

```yaml
result:
  metric: samples per second per GPU, geometric mean over the reference row's points
  unit: samples/s/GPU
  repeats: 3
  seed: 42
  baseline: 6.8
  value: 6.84
  conditions: 'reference row qwen3-4b-offline-grpo-1gpu (scripts/benchmarks/reference/rows.yaml), 100 steps, one discarded
    warm-up launch per side per point, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain
    1.0055 (+0.55%): the geometric mean of the speedups of the 2 points both sides fit, a point within noise counted as 1.0
    (seq 6k, batch 1). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean.
    Peak allocated GiB, base/head: seq 6k, batch 1 31.5/31.5; seq 6k, batch 8 31.6/31.6. Median seconds from launch to the
    end of step 1, base/head: seq 6k, batch 1 56.2/56.2; seq 6k, batch 8 57.5/56.7. Median seconds from launch to the start
    of the measured window, base/head: seq 6k, batch 1 57.2/57.1; seq 6k, batch 8 60.2/59.4. Step-1 gradient norm, the base''s
    median and range and the head''s median, printed and not judged: seq 6k, batch 1 3.3 (3.3 to 3.3)/3.3; seq 6k, batch 8
    1.4 (1.4 to 1.4)/1.4. The update record, printed and not judged: the fewest parameters an optimizer step ran over while
    they held a gradient, base/head, and whether every repeat''s optimizer steps matched the first base repeat''s: seq 6k,
    batch 1 398/398, as the first base repeat; seq 6k, batch 8 398/398, as the first base repeat.'
  points:
  - label: seq 6k, batch 1
    baseline: 4.12
    value: 4.46
  - label: seq 6k, batch 8
    baseline: 11.2
    value: 11.3
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

One launch of the row on one H200 GPU, about 2 minutes. The full sweep is `python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

The CPU layer reproduces with `python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16`.


## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- **Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM):** Ran official 3-repeat `compare.py` benchmarks against
  `db5cca3f2f529557a50dc9c76d116469dfbbdb32` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, plus `ruff 0.9.10`, `tests/cpu/conventions/`,
  `tests/cpu/benchmarks/`, `tests/cpu/model_loading/test_gigatoken_backend.py`, and downstream SFT `int32` collator
  verification.
- **Modal (`NVIDIA H200`):** Executed the official 3-repeat `compare.py` sweep of `qwen3-4b-offline-grpo-1gpu` (2/2 points, head `c2e6e44f3b0e`).
