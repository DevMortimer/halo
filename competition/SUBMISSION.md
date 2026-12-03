# Submission: `opt-mistral-stacked` (`opt-mistral`)

- Branch of the public fork that holds the final code: `opt-mistral-stacked`
- Team lead: @DevMortimer
- **Track:** `opt-mistral` (`optimization.category: data-processing`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `mistral-small-4-data-processing-cpu16`
- **Model:** `mistralai/Mistral-Small-4-119B-2603`

## Summary of Changes

This branch contains only the 8 files required to accelerate offline text tokenization and Best-Fit Decreasing (BFD)
packing on CPU, with zero unrelated GPU or distributed modifications:

1. **`halo/model_loading/tokenizer_backend.py` & `halo/env.py`:** Adds a parity-verified `gigatoken` fast path
   (`https://github.com/marcelroed/gigatoken`) and the `HALO_FAST_TEXT_GIGATOKEN` toggle (documented in
   `agent-docs/reference/configuration-reference.md`).
2. **`halo/data/preprocessed/tokenization.py` & `halo/data/preprocessed/prepare_dataset_tool.py`:** Streams Arrow
   UTF-8 buffers zero-copy into the verified BPE encoder, avoids redundant per-row Python object creation, stamps
   fingerprinted cache keys covering tokenizer content hash, `text_field`, EOS handling, `max_length`, and row count,
   and stores token IDs as Arrow `int32` lists.
3. **`halo/data/pipeline/coordinated_map.py` & `halo/data/sources/loading.py`:** Vectorizes BFD bin packing directly
   on PyArrow list columns (`_fast_pack_bfd`) and skips redundant map overhead when already materialized in Arrow.
4. **`tests/cpu/model_loading/test_gigatoken_backend.py`:** Regression tests covering live parity verification,
   in-memory `add_tokens` rejection, cache-key fingerprinting, and `HALO_FAST_TEXT_GIGATOKEN=0` opt-out.

## Differences from Base Approach & Limitations

Disclosures vs Stock `db5cca3f2f52`:

- **Automatic `gigatoken` upgrade (`tokenizer_backend="hf"`):** In text-mode preprocessing (`mode="text"`,
  `train_on_completions_only=False`), when `HALO_FAST_TEXT_GIGATOKEN` is not set to `0`, Halo loads a `gigatoken`
  instance from the tokenizer's files and verifies exact token-ID parity against the HF tokenizer across a fixed
  multilingual/code/punctuation probe plus every special and added token, and asserts exact vocabulary-size equality
  with `len(tokenizer)`. Any mismatch, unsupported tokenizer type, or in-memory `add_tokens` extension falls back
  automatically to the stock Hugging Face `tokenizers` Rust backend. Setting `HALO_FAST_TEXT_GIGATOKEN=0` disables
  the fast path and background loader entirely.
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

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

One launch of the row on 16 pinned CPUs of an AMD EPYC 7R13 Processor, no GPU (`run.gpus: 1` is the row's convention for a data-processing or tokenization row). Takes about 8 minutes.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- **Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM):** Ran official 3-repeat `compare.py` benchmarks against
  `db5cca3f2f529557a50dc9c76d116469dfbbdb32` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, plus `ruff 0.9.10`, `tests/cpu/conventions/`,
  `tests/cpu/benchmarks/`, `tests/cpu/model_loading/test_gigatoken_backend.py`, and downstream SFT `int32` collator
  verification.

## Official `compare.py report` Output

```yaml
result:
  metric: rows per second over the whole pinned text sample, on 16 pinned CPUs
  unit: rows/s
  repeats: 3
  baseline: 2366.6
  value: 29052.9
  conditions: 'reference row mistral-small-4-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16
    map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 12.2760 (+1127.60%): the geometric mean of the speedups
    of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every
    repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the
    head''s warm-up launch: whole sample 60.2/25.0, 25.4. Seconds the head''s median saves in the clock and from launch to
    exit: whole sample 38.8/35.2. The head''s warm-up launch in the clock over its measured median: whole sample 1.06. CPU
    seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.71/0.18 by process tree, 0.71/0.18
    by cgroup.'
  points:
  - label: whole sample
    baseline: 2366.6
    value: 29052.9
```
