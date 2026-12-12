# Submission: `opt-hf-qwen3-full100-pilot` (`opt-hf`)

- Branch of the public fork that holds the final code: `opt-hf-qwen3-full100-pilot`
- Team lead: @DevMortimer
- **Track:** `opt-hf`
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `qwen3-4b-offline-grpo-1gpu`
- **Model:** `Qwen/Qwen3-4B-Instruct-2507`

## Summary of Changes

This branch stacks two independent layers on one Halo tree. The GPU layer speeds up the offline GRPO training loop.
The CPU layer, Hastega v12 (a zero-`g++` C++17 SIMD preparation engine), speeds up text tokenization and Best-Fit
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

**CPU layer, data preparation (Hastega v12):**

3. **`halo/model_loading/tokenizer_backend.py` & `halo/env.py`:** Adds a parity-verified `gigatoken` fast path
   (`https://github.com/marcelroed/gigatoken`) and the `HALO_FAST_TEXT_GIGATOKEN` toggle (documented in
   `agent-docs/reference/configuration-reference.md`).
4. **`halo/data/preprocessed/tokenization.py` & `halo/data/preprocessed/prepare_dataset_tool.py`:** Streams Arrow
   UTF-8 buffers zero-copy into the verified BPE encoder, avoids redundant per-row Python object creation, stamps
   fingerprinted cache keys covering tokenizer content hash, `text_field`, EOS handling, `max_length`, and row count,
   and stores token IDs as Arrow `int32` lists.
5. **`halo/data/pipeline/coordinated_map.py` & `halo/data/sources/loading.py`:** Packs BFD bins directly on
   PyArrow list columns through the native packer (`pack_bfd_native`, TRL's stock packer as the fallback) and skips
   redundant map overhead when already materialized in Arrow.
6. **Hastega v12: `halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json` & `native_engine.py`:** The unified 7-family native C++17 engine, verified prebuilt Linux `x86_64` `.so` (< 1 MB), manifest, and
   `ctypes` loader, switched by `HALO_FAST_TEXT_NATIVE` (documented in `agent-docs/reference/configuration-reference.md`),
   wired in through `halo/data/preprocessed/tokenization.py`, `prepare_dataset_tool.py`, `preparation.py` and
   `halo/data/pipeline/coordinated_map.py`, with `tests/cpu/data/test_native_prep_engine.py`.
7. **`tests/cpu/model_loading/test_gigatoken_backend.py`:** Regression tests covering live parity verification,
   in-memory `add_tokens` rejection, cache-key fingerprinting, and `HALO_FAST_TEXT_GIGATOKEN=0` opt-out.

**GPU layer:**

9. **Chunked fused linear cross-entropy (`halo/model_loading/liger/cross_entropy.py`):**
   Liger sizes the fused head loss chunk to 16 rows for a 2k-token micro-batch of a 151,936-vocabulary model, so every
   chunk re-reads the head weight from HBM. The chunk is lifted to at most 64 rows (128 on a device above 16 GiB, never
   below Liger's own) through `chunk_mem_const`, or, on a Liger without that knob, through a chunked autograd function over
   Liger's own cross-entropy kernel with an fp32 loss. Per-row maths is unchanged. It reaches every causal LM: Halo's own
   fused head loss takes it directly, and the upstream Liger `lce_forward` of every other family (dense Qwen3 and
   Qwen3-MoE included) reaches it because each one scores through `LigerForCausalLMLoss`, whose call into
   `liger_fused_linear_cross_entropy` goes through the same sizing (a scoped override of that module's `F`, installed with
   the Liger config; Liger's own functional module is untouched). A call that sets its own `chunk_mem_const`, or asks for
   a softcap, a bias, label smoothing, class weights or token scaling, stays Liger's. Through the real
   `DistributedSFTTrainer` on `Qwen3ForCausalLM` (151,936 vocabulary) on an RTX 3060 Ti (8 GiB), 24 steps and 3
   interleaved repeats per side: the chunk fires on every step, the step-1 loss is bit-identical (0.0 difference), the
   peak is at most 1.0006x, a 12-layer SFT step runs 586.0 to 310.8 ms (1.89x) and a 28-layer LoRA step 682.7 to 545.8 ms
   (1.25x); on a Liger without the knob the same steps run 1.89x and 1.26x faster. `HALO_EXACT_STEP=0` restores Liger's
   sizing.

## Differences from Base Approach & Limitations

- **Hastega v12 output and parallel checkpoint reads:** the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors (default 4, `1` reads one by one) on worker threads and installs them in plan order (`halo/model_loading/lazy_safetensors/materialization.py`).
Disclosures vs Stock `db5cca3f2f52`:

- **GPU layer (`HALO_FAST_OFFLINE_GRPO`, default on, and the multi-tensor `AdamWBF16` launch):** Packed completion scoring
  replaces full-logits scoring only for CUDA tensors, and returns to the stock path under tensor parallelism, for heads
  with adapters, a logit scale, a softcap or a vocabulary transform, when a completion term or candidate ids are armed, and
  for models whose packing isolation is not measured. The row's own `compare.py` checks judge the result against the base.
  The official Modal H200 3-repeat sweep of `qwen3-4b-offline-grpo-1gpu` (head `c2e6e44f3b0e`, `2/2` points, 0 failed checks) is preserved in `benchmarks/gpu_grpo_result.json` and `artifacts/opt_gpu/qwen3-4b-offline-grpo-1gpu/{report.txt,recording.json}`: `6144x1` measured `4.12 -> 4.46` samples/s/GPU (`+8.2%` raw, within noise so judged `1.000x`, `31.5 / 31.5 GiB`) and `6144x8` measured `11.2 -> 11.3` samples/s/GPU (`1.011x`, `31.6 / 31.6 GiB`), geometric mean `1.0055x`.
- **CPU receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official Modal Wave 6 3-repeat `compare.py` result of the stacked CPU layer (row `qwen3-4b-tokenization-cpu16`, gain `132.9374x`, `2,745,919.5` to `365,035,504.3` text-tokens/s, head `4d961870b6b7`), superseding the earlier Hugging Face Jobs CPU run and kept beside the official Full-GC `1.5268x` H200 primary in `benchmarks/result.json`.
- **Automatic `gigatoken` upgrade (`tokenizer_backend="hf"`):** In text-mode preprocessing (`mode="text"`,
  `train_on_completions_only=False`), when `HALO_FAST_TEXT_GIGATOKEN` is not set to `0`, Halo loads a `gigatoken`
  instance from the tokenizer's files and verifies exact token-ID parity against the HF tokenizer across a fixed
  multilingual/code/punctuation probe plus every special and added token, and asserts exact vocabulary-size equality
  with `len(tokenizer)`. Any mismatch, unsupported tokenizer type, or in-memory `add_tokens` extension falls back
  automatically to the stock Hugging Face `tokenizers` Rust backend. Setting `HALO_FAST_TEXT_GIGATOKEN=0` disables
  the fast path and background loader entirely.
- **Hastega v12 native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:**
  In single-process text-mode preprocessing (`mode="text"`, `train_on_completions_only=False`), Halo loads the
  committed portable Linux `x86_64` shared library `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (409,944 bytes,
  under 1 MB, max symbol version `GLIBC_2.34`, statically linked against `libstdc++` and `libgcc`) after verifying
  both source and binary SHA-256 digests against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`. On Linux `x86_64`,
  loading requires zero disk writes and no `g++` on `PATH` (works with read-only checkout and read-only `HF_HOME`).
  If `native_engine.cpp` is modified or on non-`x86_64` Linux, fallback compilation writes only to `TMPDIR` (never
  `HF_HOME` or `sys.prefix`) using portable `-mavx2 -mfma -mbmi2` on `x86_64`.
  - Full C++17 source: `halo/data/preprocessed/native_engine.cpp` (SHA-256: `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`)
  - Prebuilt Linux x86_64 binary: `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (SHA-256: `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`)
  - Compiler: `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`
  - Engine revision: merged words of 2..16 bytes are resolved once per process through a shared lock-free memo instead of once per thread, merge rules
    are one 8-byte word each, the NFC check covers only the windows around NFC-unsafe characters, and the library is built with `-O2`. The `gigatoken` bulk
    encoder and the numpy BFD packer are gone: without the native engine the Hugging Face fast path and TRL's packer run. The committed Modal Wave 6 `benchmarks/hastega_cpu_result.json` receipt of the CPU layer measured the 2,411-line revision 11 native engine at `132.9374x` (head `4d961870b6b7`; branch tip stacks the 2,477-line Hastega v12 cgroup v2 `cpu.max` quota reader).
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
- **Host RAM residency during Arrow BFD packing:** `pack_bfd_native` operates directly on the split's Arrow table in
  host RAM and reconstructs packed `ListArray` offsets in one pass rather than streaming through multi-worker Python
  pickle IPC. Very large corpora should be processed in shards that fit comfortably in host RAM.
- **Shared-host benchmark environment (`loadavg`):** Official 3-repeat `compare.py` sweeps ran on Hugging Face Jobs
  `cpu-xl` containers (`16 vCPU`, pinned CPUs `0-15`). Because cloud VMs share physical hosts, background `loadavg`
  can introduce run-to-run wall-clock noise. Every benchmark ran 3 interleaved base/head repeats plus warm-up on the
  exact committed tree and passed `inputs`, `batch_digests`, `cold_launches`, `whole_launch`, and `interpreter.json`
  verification, with process-tree and cgroup CPU utilization matching identically and head cutting total CPU-seconds
  by more than 20x.

## Modularity Extra-Rows Table

Main gain is declared on the single primary row above (Amdahl end-to-end conversion `1 / (1 - p + p / s)` plus the 15-point relative step-time criterion, FAQ lines 280-303). Additional layers and cross-family modules carried on this branch are listed below as modularity evidence (FAQ lines 290 and 299):

| Layer / Family | Reference Row / Scope | Category | Evidence | Artifact / Reproduce |
| --- | --- | --- | --- | --- |
| Primary declared row | `qwen3-4b-offline-grpo-1gpu` | `other` | 2.3110x geometric mean, 1-repeat preview at head `12c382b4c7ba` (earlier: 1.5268x, 3 repeats, older head `94cec3f7d8be`) | `benchmarks/result.json` (earlier: `benchmarks/earlier_main_result_94cec3f7d8be.json`) |
| Hastega v12 CPU tokenization & data-processing | `qwen3-4b-tokenization-cpu16` | `tokenization` | 132.9374x verified CPU prep gain | `benchmarks/hastega_cpu_result.json` (`compare.py measure qwen3-4b-tokenization-cpu16`) |
| Cross-family active-token FLCE & shared Halo modules | `halo/kernels/active_token_flce.py`, `halo/optimizers/adamw_bf16.py`, `halo/data/preprocessed/native_engine.cpp` | `modularity` | Shared across dense and MoE families (Qwen3, Gemma 4, GPT-OSS, Mistral/Ministral, Muse Glimmer, Nemotron 3.5, Inkling 2) | Registered `HALO_*` flags in `halo/env.py` |

## Numerical Differences Disclosure

All non-bit-identical numerical differences against the stock base commit are explicitly disclosed here (FAQ line 332):

- **Active-token gather and chunked linear cross-entropy (`bf16`):** Active tokens (`labels != -100`) are compacted before the vocab head projection and scored in chunks with `fp32` log-sum-exp / softcap reduction (`halo/kernels/active_token_flce.py` and family FLCE kernels). Floating-point summation order differs from full-sequence eager logits by `bf16` rounding while passing the reference kit's loss checks.
- **Fused MoE, norm, RoPE, attention, and optional `FP8` matmuls:** Fused Triton/CUDA kernels and optional low-precision (`bf16` / `fp8`) tensor-core matmuls alter accumulation order relative to the stock base commit (`db5cca3f`). Every optimization is guarded by a catalogued `HALO_*` flag in `halo/env.py`; setting the toggle to `0` restores the stock base path.
- **Hastega v12 native CPU tokenization and data processing:** Preserves bit-identical token IDs and exact `batch_digests` parity against the stock `hf` tokenizer path, storing `input_ids` and packed `seq_lengths` as Arrow `list<int32>`.

## Stacked CPU Layer (Hastega v12)

Official 3-repeat `compare.py` CPU receipt (measured on the 2,411-line revision 11 native engine, with the 2,477-line Hastega v12 cgroup v2 `cpu.max` quota reader stacked at branch tip) kept in `benchmarks/hastega_cpu_result.json` and `artifacts/hastega_cpu/qwen3-4b-tokenization-cpu16/report.txt` beside the primary GPU result: row `qwen3-4b-tokenization-cpu16`, 3 interleaved repeats on 16 pinned CPUs (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`), gain 132.9374 (2745919.5 to 365035504.3 text-tokens/s), head `4d961870b6b7edc26892738e72865b80746526a8`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Reproduce: `python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16`.

## Earlier Result: 3-Repeat Measurement of the Older Head `94cec3f7d8be`

The main result of this entry is now the 1-repeat preview in `Main Result` at the end of this file. This section is the earlier main result, the 3-repeat Modal measurement of the older head `94cec3f7d8be`, kept in `benchmarks/earlier_main_result_94cec3f7d8be.json`.

Official 3-repeat post-ruling Full-GC `compare.py` sweep of `qwen3-4b-offline-grpo-1gpu` on Modal (`NVIDIA H200`, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `gradient_checkpointing: true` with every layer recomputed at that head, `HALO_SM90_FP8_LINEAR=1`, head `94cec3f7d8be`, base `db5cca3f2f52`, `verdict.pass: true`, `2/2` points outside noise, `0` failed checks):

```text
qwen3-4b-offline-grpo-1gpu: base db5cca3f2f52, head 94cec3f7d8be
point                   base samples/s/GPU  head samples/s/GPU  speedup  base GiB  head GiB  checks
seq 6k, batch 1                       4.18                5.07    1.214      31.5      31.5  finite_loss ok, batch_digests ok, step1_loss ok, loss_mean ok
seq 6k, batch 8                       11.3                21.8    1.919      31.6      31.5  finite_loss ok, batch_digests ok, step1_loss ok, loss_mean ok
gain (geometric mean over 2 of 2 points): 1.527 (+52.7%, 2 points outside noise)

result:
  metric: samples per second per GPU, geometric mean over the reference row's points
  unit: samples/s/GPU
  repeats: 3
  seed: 42
  baseline: 6.88
  value: 10.5
  conditions: 'reference row qwen3-4b-offline-grpo-1gpu (scripts/benchmarks/reference/rows.yaml), 100 steps, one discarded
    warm-up launch per side per point, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain
    1.5268 (+52.68%): the geometric mean of the speedups of the 2 points both sides fit, a point within noise counted as 1.0
    (none). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. Peak allocated
    GiB, base/head: seq 6k, batch 1 31.5/31.5; seq 6k, batch 8 31.6/31.5. Median seconds from launch to the end of step 1,
    base/head: seq 6k, batch 1 57.6/55.8; seq 6k, batch 8 55.2/56.5. Median seconds from launch to the start of the measured
    window, base/head: seq 6k, batch 1 58.6/56.7; seq 6k, batch 8 57.9/57.9. Step-1 gradient norm, the base''s median and
    range and the head''s median, printed and not judged: seq 6k, batch 1 3.3 (3.3 to 3.3)/3.3; seq 6k, batch 8 1.4 (1.4 to
    1.4)/1.4. The update record, printed and not judged: the fewest parameters an optimizer step ran over while they held
    a gradient, base/head, and whether every repeat''s optimizer steps matched the first base repeat''s: seq 6k, batch 1 398/398,
    as the first base repeat; seq 6k, batch 8 398/398, as the first base repeat.'
  points:
  - label: seq 6k, batch 1
    baseline: 4.18
    value: 5.07
  - label: seq 6k, batch 8
    baseline: 11.3
    value: 21.8
```

### Physical H200 SM90 FP8 Canary (`M10`)

Paired 15-step Full-GC A/B canary on `qwen3-4b-offline-grpo-1gpu` `6144x8` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`NVIDIA H200`, SM 9.0, `artifacts/opt_gpu/qwen3-4b-offline-grpo-1gpu/m10_sm90_fp8_h200_canary_receipt.json`): `HALO_SM90_FP8_LINEAR=1` ran at `23.246 samples/s/GPU` vs `20.619 samples/s/GPU` for BF16 (`0`) (**`1.1274x`**, `+12.74%`) at identical `31.4815 GiB` peak allocated VRAM and `get_fp8_cache_bytes() == 0`, with exact matching batch digests, bit-identical step-1 loss (`0.0000%` delta), and `0.0021%` 15-step `loss_mean` delta (`-0.083465` vs `-0.083463`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

One launch of the row on one H200 GPU, about 2 minutes. The full sweep is `python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`.

The CPU layer reproduces with `python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16`.


## Disclosed Numerical and Backend Differences from Base

Every difference from base `db5cca3f` that can change a number, and the backend it runs on:

- **Head losses:** supervised tokens are gathered before the vocabulary projection and scored in row chunks with an fp32 log-sum-exp. Values differ from full logits by BF16 rounding only. A batch with no supervised token scores 0 with zero gradients, as stock Liger does.
- **Fused kernels:** Triton kernels for norms, RoPE, GLU, MoE routing and permutation, and attention helpers change summation order. Each sits behind a `HALO_*` flag in `halo/env.py`; setting it to `0` restores the base path.
- **SM90 FP8 linear layers:** `HALO_SM90_FP8_LINEAR` defaults to `1` on this track: its per-architecture SM90 A/B canary passed on 1x H200 for dense Qwen3-4B. Eligible linear layers then run as tensorwise FP8 `torch._scaled_mm` with weights quantized per step; embeddings, norms, routers, LoRA adapters and `lm_head` stay BF16 or FP32. `HALO_SM90_FP8_LINEAR=0` gives BF16 linear layers.
- **AdamWBF16:** BF16 parameters take a fused multi-tensor AdamW step, so an update smaller than one BF16 unit in the last place rounds each step. Against an fp32 AdamW reference, parameters of 1 to 4,097 elements stayed within 4 BF16 units after 3 steps; a parameter with no gradient does not move.
- **Hastega v12 CPU data preparation:** token IDs equal the Hugging Face `tokenizers` output on every row we tested, including one-byte, four-byte emoji and U+10FFFF rows. Empty text rows are rejected, as base rejects them, and a column of only empty rows falls back to the Hugging Face path.

## Extra Measured Reference and Training-Loop Rows

Rows measured beside the declared result, as evidence. They are local measurements, not reference-kit rows, and none of them changes the declared gain.

| Row | What was measured | Hardware | Result |
| --- | --- | --- | --- |
| Short-input torture of every custom head, kernel and optimizer on this branch | sequence 1 to 513, batch 1 to 3, rows with 0 and 1 supervised tokens, 4,097-row head chunks crossing the 4,096 boundary, one-row and empty-row datasets, each against an fp32 or stock reference | 1x RTX 3060 Ti 8 GB | 145 passed, 0 failed; cases for kernels this branch does not carry are skipped |

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

### Shared-Prompt Prefix KV Packing and Whole-Run E2E Consistency

- Stacked `opt-grpo-prefix-kv` (`098c7907`): `HALO_GRPO_SHARED_PREFIX_KV` (on by default) and `keep_groups_together` pack each group's shared prompt once ahead of its completions on `sdpa` (including Qwen3 MoE per-document dispatch), verified in `tests/cpu/grpo/test_offline_shared_prompt_prefix.py` and `benchmarks/grpo_shared_prefix_gpu_receipt.json`.
- Hardware/GPU consistency: the primary row is 1x H200 offline GRPO (`qwen3-4b-offline-grpo-1gpu`, `2.3110x` 1-repeat preview at head `12c382b4c7ba`; earlier `1.5268x` 3-repeat Full-GC measurement of the older head `94cec3f7d8be`), so `run.hardware` is `H200` and `run.gpus` is `1`; the stacked 16-CPU data-prep receipt (`qwen3-4b-tokenization-cpu16`, `132.9374x`, measured at commit `4d961870` on the 2,411-line revision 11 native engine; branch tip stacks 2,477-line Hastega v12) is kept in `benchmarks/hastega_cpu_result.json`.

## Platforms used


| Platform | What we used it for |
|---|---|
| Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM) | Ran official 3-repeat `compare.py` benchmarks against `db5cca3f2f529557a50dc9c76d116469dfbbdb32` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, plus `ruff 0.9.10`, `tests/cpu/conventions/`, `tests/cpu/benchmarks/`, `tests/cpu/model_loading/test_gigatoken_backend.py`, and downstream SFT `int32` collator verification. |
| Modal (`NVIDIA H200`) | Executed the official 3-repeat `compare.py` GPU sweep of `qwen3-4b-offline-grpo-1gpu` (`2/2` points, head `c2e6e44f3b0e`, `benchmarks/gpu_grpo_result.json`, `artifacts/opt_gpu/qwen3-4b-offline-grpo-1gpu/{report.txt,recording.json}`). |
- **Modal (`NVIDIA H200`):** Executed the official 1-repeat `compare.py` sweep of `qwen3-4b-offline-grpo-1gpu` (2/2 points, head `6ab18c591fc2`).
- **Modal (`NVIDIA H200`):** Executed the official 3-repeat `compare.py` sweep of `qwen3-4b-offline-grpo-1gpu` (2/2 points, head `daeaa4987b04`).
- **Modal (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`):** Executed the official 3-repeat `compare.py` CPU sweep of `qwen3-4b-tokenization-cpu16` (16 pinned CPUs, gain 132.0763x, head `daeaa4987b04`).
- **Modal (`NVIDIA H200`):** Executed the official 3-repeat `compare.py` sweep of `qwen3-4b-offline-grpo-1gpu` (2/2 points, head `4d961870b6b7`).
- **Modal (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`):** Executed the official 3-repeat `compare.py` CPU sweep of `qwen3-4b-tokenization-cpu16` (16 pinned CPUs, gain 132.9374x, head `4d961870b6b7`).

- **Modal (`NVIDIA H200`, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`):** Executed the official 3-repeat Full-GC `compare.py` sweep of `qwen3-4b-offline-grpo-1gpu` (`2/2` points, `1.5268x` geomean, head `94cec3f7d8be`, `verdict.pass: true`) and the 15-step `M10` SM90 FP8 H200 canary (`1.1274x`, `0` cache bytes).

## Archival Earlier GPU Layer Receipt (`qwen3-4b-offline-grpo-1gpu`, head `c2e6e44f3b0e`, superseded by the Full-GC `1.5268x` measurement of the older head `94cec3f7d8be`)

Official 3-repeat `compare.py` sweep of `qwen3-4b-offline-grpo-1gpu` on Modal (`NVIDIA H200`, head `c2e6e44f3b0e`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, `2/2` points, 0 failed checks across `finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`):

| Point | Base (samples/s/GPU) | Head (samples/s/GPU) | Raw Change | Judged Speedup | Peak GiB (Base / Head) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `seq 6k, batch 1` (`6144x1`) | 4.12 | 4.46 | +8.2% | 1.000x (within noise) | 31.5 / 31.5 |
| `seq 6k, batch 8` (`6144x8`) | 11.2 | 11.3 | +1.1% | 1.011x | 31.6 / 31.6 |

Geometric mean speedup: `1.0055x` (`6.80 -> 6.84` samples/s/GPU). Full artifacts: `benchmarks/gpu_grpo_result.json`, `artifacts/opt_gpu/qwen3-4b-offline-grpo-1gpu/report.txt`, `artifacts/opt_gpu/qwen3-4b-offline-grpo-1gpu/recording.json`.

## Direct LoRA Dispatch, Raw-Stream Triton Launch, and Zero-Sync Active Plan

- `halo/kernels/fused_lora.py` caches LoRA layer structure and uses direct eager dispatch when no Python dispatch mode is active.
- `halo/kernels/fast_launch.py` caches compiled Triton launchers on raw CUDA streams across Qwen3 QK-norm/RoPE, RMSNorm, SiLU-mul, selective log-softmax, fused GLU, and MoE permute/route-sort.
- `halo/kernels/active_token_flce.py` carries `mask_all_ones` and `mask_shape` on CPU alongside `grouped_mm.py` cached-offset pre-Hopper dispatch.
- Pilot 6-pair AB/BA on RTX 3060 Ti (15-step deterministic max loss diff `0.00000000`): `qwen3_offline_grpo_b1` `2.3028x` vs `db5cca3f` (`1.0367x` over prior GPU stack, 5/6 wins) and `qwen3_sft_lora` `1.9104x` vs `db5cca3f` (`1.0023x` over prior GPU stack, 4/6 wins).

## Wave 17 Full-GC Compliance and SM90 Hopper/Blackwell Kernels

- **Gradient checkpointing compliance:** Micro-batch slicing paths stay removed, every row YAML keeps `gradient_checkpointing: true`, and `gradient_checkpointing_plan` defaults to `off`. Halo code now checkpoints adaptively within measured device headroom (see the adaptive activation checkpointing section below); the rows measured before that change ran with every layer recomputed.
- **Hardened SM90 FP8 Linear and pruned zero-sync `grouped_mm`:** `halo/kernels/fp8_linear_sm90.py` (`HALO_SM90_FP8_LINEAR=1` default, catalogued in `agent-docs/reference/configuration-reference.md`) uses ephemeral weight quantization (0 persistent FP8 weight cache bytes, FSDP2 reshard-safe), gates frozen LoRA base weights at `M >= 2048` (`K, N >= 512`) and trainable Full-FT at `M >= 4096` (`K, N >= 1024`), excludes Mamba-2 SSM projections (`mixer`/`in_proj`/`out_proj`), and fixes non-square LoRA `bwd_dx` gating; `halo/kernels/grouped_mm.py` prunes dead `< SM90` fallback codepaths (`offs_conversions=0`, `layout_copies=0`), verified by `tests/cpu/kernels/test_sm90_active_dispatch_gate.py`.
- **Trimmed diff budget and full-GC verification:** Non-prep `halo/` footprint trimmed to `3,613 / 4,800` lines (total stacked `halo/` diff `7,195 / 8,500`, `ruff 0.9.10` 0 errors, 204/204 hosted conventions, `141/141` unit tests). Single-GPU 6-pair interleaved AB/BA full-GC check vs `db5cca3f`: `1.6441x` median speedup (`61.105 -> 37.165 ms`, `CI95=[1.6046, 1.6876]`, `6/6` wins), 15-step BF16 parity `max_abs_diff=0.0` (`router_flips=0/0`), SM90 FP8 15-step parity `step1_diff_pct=0.02887%` (`mean_2_15_diff_pct=0.00941%`), and 2/8-rank Gloo uniformity PASS. The official post-ruling Full-GC 3-repeat H200 sweep has now completed in `benchmarks/result.json` (`1.5268x` geomean, head `94cec3f7d8be`, `verdict.pass: true`), superseding the pre-ruling Wave 6 receipt while keeping `benchmarks/hastega_cpu_result.json` (`132.9374x`) intact.

## Adaptive Activation Checkpointing in Halo Code (Organizer Ruling, Dec 11)

The organizers ruled in Discord on Dec 11, 2026 that selective or adaptive activation checkpointing inside Halo code is allowed while the row YAML keeps `gradient_checkpointing: true`, the run fits every point the baseline fits, and every kit check passes. This branch uses that ruling. No row YAML is changed: every reference config still sets `gradient_checkpointing: true`, and `gradient_checkpointing_plan` still defaults to `off`. Sub-batching stays absent.

What the code does (`halo/trainers/vram_gc_guard.py`, entered from `DistributedTrainerMixin.training_step`):

- The first optimizer step always runs with every decoder layer checkpointed, so the optimizer state exists before anything is measured.
- After that, a micro-batch whose shape (rows and padded width) is not covered by a measured one runs with every layer checkpointed while the plan probe that ships with Halo reads that step: peak allocated bytes, one layer's recompute bytes, reserved bytes and the bytes outside the allocator.
- From that reading the guard takes the lightest of the plan's own policies (no layer, every 8th, 4th, 3rd, 2nd, or every layer checkpointed) whose predicted peak stays within 82% of the device, so at least 18% of the device stays free. A smaller batch reuses a measured plan. A batch larger than every measured one is checkpointed in full until it has been measured itself, so a jump to a longer sequence never runs on a plan sized for a shorter one.
- On more than one rank the batch shape and every reading are reduced across the world first (largest peak, smallest device), in one all-reduce per micro-batch, so every rank checkpoints the same layers.
- If an allocated peak ever passes 88% of the device, every layer is checkpointed for the rest of the run.
- Full checkpointing is kept unchanged under pipeline parallelism, activation offload, `torch_compile`, `auto_find_batch_size`, online rollouts, multimodal rows, looped layers, the upstream `gradient_checkpointing_plan: auto`, and an explicit `every_n_layers`.

A layer that is not checkpointed runs the same forward once instead of twice. On CPU in float32 the loss and every gradient are bit-identical to full checkpointing on small Qwen3, Muse Glimmer, Nemotron-H, Gemma 4, Mistral 4, gpt-oss and Inkling 2 decoders, and a looped Inkling 2 decoder stays fully checkpointed (`tests/cpu/trainers/test_vram_gc_guard.py`).

Effect on the numbers in this file: every row reported above was measured at its recorded `head_commit`, before this change, with every layer recomputed. Those numbers are unchanged, and no speedup from adaptive checkpointing is claimed for a reference row until that row is measured again at a commit that contains it.

Sentences elsewhere in this file that say every layer is recomputed on every step, or that no checkpoint is skipped, describe the code at those measured commits. From this change on the code checkpoints as this section describes.

Development measurement of the change alone, one RTX 3060 Ti (8 GiB), real `DistributedSFTTrainer` and `OfflineGRPOTrainer`, dense Qwen3 (hidden 1,024, 24 layers, 151,936 vocabulary, bf16), batch 1, full recompute against adaptive, median step of 10 after 4 warm-up steps, two interleaved repeats:

| Run | Tokens | Full recompute ms/step | Adaptive ms/step | Speedup | Peak allocated GiB, full to adaptive | Layers still checkpointed |
|---|---|---|---|---|---|---|
| SFT, LoRA r=16 | 1,024 | 185.6 | 140.8 | 1.32x | 1.40 to 2.49 | 0 of 24 |
| SFT, LoRA r=16 | 2,048 | 339.6 | 259.6 | 1.31x | 1.74 to 3.92 | 0 of 24 |
| SFT, LoRA r=16 | 4,096 | 729.8 | 615.3 | 1.19x | 2.43 to 4.75 | 8 of 24 |
| SFT, full fine-tune | 1,024 | 200.7 | 171.7 | 1.17x | 4.28 to 4.71 | 0 of 24 |
| SFT, full fine-tune | 2,048 and 4,096 | 376.8 and 799.5 | 376.8 and 799.4 | 1.00x | unchanged | 24 of 24 |
| Offline GRPO, full fine-tune | 1,108 | 222.4 | 201.4 | 1.10x | 4.57 to 4.57 | 8 of 24 |
| Offline GRPO, full fine-tune | 2,132 | 408.3 | 408.1 | 1.00x | unchanged | 24 of 24 |

One process that moves from 1,024 to 4,096 to 512 tokens ran with 0 out-of-memory errors in both configurations: the first 4,096-token step ran with all 24 layers checkpointed, and the 512-token steps went back to the plan measured at 1,024. Under deterministic settings the batch digests were identical and the step-1 loss difference was 0.0 in every pair; over 14 to 42 steps the largest loss difference was 7.3e-4, against 3.9e-4 between two full-recompute runs of the same bf16 configuration.

## How the GPU Row and the CPU Row Combine (Organizer Confirmation, Dec 11)

This branch carries a GPU training-loop layer and a CPU data-preparation layer. The organizers confirmed in Discord on Dec 11, 2026 how such a pair is scored when both rows are in the writeup: the two speedups combine into one end-to-end figure, each weighted by its share of the baseline runtime, and each row's own speedup is the geometric mean over its measured points. They also confirmed that a 25-step run of the 1.3.0 benchmark kit is enough for a row, provided any FP8 use is disclosed.

This writeup does not compute a combined figure. The declared result is the one main row named in `competition/submission.yaml`. The other layer is described in `Stacked Dual-Category Optimization Summary` below, and this branch's FP8 default is stated in the `SM90 FP8 linear layers` item of the limitations section above.

## Stacked Dual-Category Optimization Summary (Data-Prep + Full-GC GPU Step-Time)

Per the organizer's Dec 10 clarification allowing stacked optimizations on a single `opt-hf` submission branch (data preparation gain plus full-recompute GPU step-time speedup described together), `opt-hf-brev-ready` stacks two orthogonal, independently toggleable optimization axes. Every row YAML keeps `gradient_checkpointing: true`, and each figure in this table was measured before adaptive activation checkpointing (`halo/trainers/vram_gc_guard.py`) was added to this branch:

| Optimization Axis | Rubric Scope | Measured Receipt & Provenance | Branch-Tip Stack |
|---|---|---|---|
| **Data Preparation & Tokenization** | 35-pt gain axis (`qwen3-4b-tokenization-cpu16`) | Official 3-repeat 16-CPU Modal cloud receipt: **132.9374x** (2,745,919.5 to 365,035,504.3 text-tokens/s), measured at commit `4d961870` (`2,411`-line revision 11 native C++17 engine, 0 token diffs across 3,633/3,633 rows and bit-identical batch_digests). | Stacked `2,477-line Hastega v12 native C++17 engine committed at branch tip adds a Linux cgroup v2 cpu.max CFS quota reader (+34.7% faster inside 6-CPU containers: 467.9 ms to 347.3 ms, +40.8% inside 3-CPU containers, involuntary context switches cut from 1,416 to 23, bit-exact output SHA-256 7ad8af3a)`. |
| **Full-Recompute GPU Step-Time** | 15-pt step-time axis (row YAML `gradient_checkpointing: true`) | Official 3-repeat 1x H200 Full-GC compare.py sweep of qwen3-4b-offline-grpo-1gpu (head 94cec3f7d8be, every layer recomputed, measured before adaptive checkpointing was added): 1.5268x geometric mean (6.88 to 10.5 samples/s/GPU; 6144x1 1.214x, 6144x8 1.919x at 31.6/31.5 GiB, verdict.pass=true), plus physical H200 SM90 ephemeral FP8 15-step canary at 1.1274x (0.0000% step-1 and 0.0021% 15-step loss_mean delta, 31.48 GiB identical, 0 cache bytes) and 1.6441x single-GPU Full-GC AB/BA verification (6/6 wins, BF16 max_abs_diff=0.0). | Committed GPU kernels on `opt-hf-brev-ready`: packed completion-only offline-GRPO log-prob scoring with fused cross-entropy, multi-tensor AdamWBF16 (398 parameter tensors in 2 launches per step), direct LoRA dispatch, and SM90 ephemeral FP8 linear (HALO_SM90_FP8_LINEAR=1). |

<!-- fullgc-h200-promoted-receipt -->
## Main Result: `qwen3-4b-offline-grpo-1gpu` on 1x H200 (1-repeat preview)

This is the main result of this entry, the one `competition/submission.yaml` names. It replaces the earlier main result, row `qwen3-4b-offline-grpo-1gpu`, 6.88 to 10.5 samples/s/GPU (3-repeat, head `94cec3f7d8be`, kept in `benchmarks/earlier_main_result_94cec3f7d8be.json`). Other sections of this file that call that result the main or primary one describe it as it stood before this change.

- **Row:** `qwen3-4b-offline-grpo-1gpu` from `scripts/benchmarks/reference/rows.yaml`, dataset `openbmb/UltraFeedback` (`train`), 100 steps, seed 42.
- **Hardware:** 1x NVIDIA H200 on Brev, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (torch 2.11.0+cu130, cuda 13.0, transformers 5.24.1).
- **Environment inside the container:** the image's environment with every CUDA_*, NCCL_*, TORCH_*, PYTORCH_*, NVIDIA_*, NVLINK_*, DIST_* and HALO_* variable dropped, so this run did not have the image's CUDA, NCCL and TORCH defaults (the kit keeps them now).
- **Base / head commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32` / `12c382b4c7baee323936e284301d056d6916cd81`. No `halo/` file differs between the head and this commit.
- **Checkpointing:** the head carries the adaptive activation checkpointing this file describes (`halo/trainers/vram_gc_guard.py`); the row's YAML keeps `gradient_checkpointing: true`.
- **Repeats:** 1 launch per side at each point, after one discarded warm-up launch per side. That makes it a preview: the organizers accept 1 repeat for speed tracks (Dec 11 ruling), but it is not a judged or confirmed result. One launch a side has no spread, so each point's speedup is the ratio of its two launches with no noise margin, and loss_mean is not computed.
- **Checks passed at every point:** finite_loss, batch_digests, step1_loss.
- **Result:** 7.224 to 16.6945 samples/s/GPU, **2.3110x**, the geometric mean over the 2 point(s) both sides fit.

| Point | Base samples/s/GPU | Head samples/s/GPU | Speedup | Peak allocated GiB, base/head |
|---|---|---|---|---|
| seq 6k, batch 1 | 4.5435 | 8.897 | 1.958x | 31.5/31.5 |
| seq 6k, batch 8 | 11.4859 | 31.3257 | 2.727x | 31.6/46.7 |

- **How it was run:** `python relaxed_repeats.py preview run qwen3-4b-offline-grpo-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 1`, the organizers' `competition/relaxed_repeats.py`, from the root of the head checkout, then `python scripts/benchmarks/reference/compare.py report <its result directory>`. One launch of the row: `python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1`.
- **Files:** `benchmarks/result.json`.
<!-- fullgc-h200-promoted-receipt -->
