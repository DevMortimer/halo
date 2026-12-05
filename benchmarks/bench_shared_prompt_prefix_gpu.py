"""Three ways to score one offline GRPO micro-batch on a GPU, on real Qwen3 weights with LoRA and activation
checkpointing: the padded rows as stock transformers runs them, every row packed whole (the prompt copied once per
completion), and each group's prompt packed once ahead of its completions. Stages: ``timing`` (step time, query
tokens, peak memory), ``maxbatch`` (largest micro-batch before OOM), ``parity`` (each layout's loss at the same weights over a training run) and
``moe`` (top-k expert flips on a scaled Qwen3 MoE between the two packed layouts, in float64, float32 and half
autocast, with the stock padded layout as a noise-floor control).

The halo packages are stubbed to their directories so only the two packed-row modules and their light imports load:
nothing here imports ``halo.optimizers.muon``, ``fla`` or FSDP. Run it from the checkout, for example
``python benchmarks/bench_shared_prompt_prefix_gpu.py --models Qwen/Qwen3-1.7B --stages timing,parity --out out.json``.
"""

import argparse
import gc
import importlib
import json
import statistics
import sys
import time
import types
from contextlib import contextmanager, nullcontext
from itertools import accumulate
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRMSNorm

REPO = Path(__file__).resolve().parents[1]
STUBBED_PACKAGES = (
    "halo",
    "halo/trainers",
    "halo/trainers/grpo",
    "halo/models",
    "halo/models/attention",
    "halo/models/introspection",
    "halo/models/moe",
    "halo/runtime",
)
MODES = ("padded", "replicated", "shared")
CHUNK_ROWS = 1024
LOSS_SCALE = 1024.0
PROBE_GROUPS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


class Halo(NamedTuple):
    packed_forward: types.ModuleType
    packed_sdpa: types.ModuleType
    segment_markers: types.ModuleType


def load_halo() -> Halo:
    """Real source of the packed-row modules under bare package stubs, so no package ``__init__`` runs. The MoE family
    table is the one heavy leaf ``segment_markers`` reaches and the packed scoring never reads."""
    for package in STUBBED_PACKAGES:
        stub = types.ModuleType(package.replace("/", "."))
        stub.__path__ = [str(REPO / package)]
        sys.modules[stub.__name__] = stub
    family_specs = types.ModuleType("halo.models.moe.family_specs")
    family_specs.find_moe_family_spec_for_config = lambda config: None
    sys.modules[family_specs.__name__] = family_specs
    return Halo(
        importlib.import_module("halo.trainers.grpo.packed_forward"),
        importlib.import_module("halo.models.attention.packed_sdpa"),
        importlib.import_module("halo.models.segment_markers"),
    )


HALO = load_halo()


def log(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


class Batch(NamedTuple):
    """One micro-batch of ``groups`` groups of ``group_size`` completions, every prompt ``prompt_len`` real tokens."""

    ids: torch.Tensor
    mask: torch.Tensor
    prompt_ids: torch.Tensor
    targets: torch.Tensor
    advantages: torch.Tensor
    lengths: list[int]
    prompt_len: int
    group_size: int


def make_batch(seed: int, groups: int, group_size: int, prompt_len: int, comp_len: int, vocab: int) -> Batch:
    gen = torch.Generator().manual_seed(seed)
    rows = groups * group_size
    low, high = 1000, vocab - 1000
    prompts = torch.randint(low, high, (groups, prompt_len), generator=gen).repeat_interleave(group_size, 0)
    lengths = torch.randint(comp_len // 2, comp_len + 1, (rows,), generator=gen)
    valid = torch.arange(comp_len) < lengths[:, None]
    completions = torch.randint(low, high, (rows, comp_len), generator=gen).masked_fill(~valid, 0)
    rewards = torch.randn(groups, group_size, generator=gen)
    advantages = ((rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)).reshape(rows)
    ids = torch.cat([prompts, completions], dim=1)
    return Batch(
        ids.cuda(),
        torch.cat([torch.ones_like(prompts), valid.long()], dim=1).cuda(),
        prompts,
        torch.cat([completions[i, :n] for i, n in enumerate(lengths.tolist())]).cuda(),
        advantages.cuda(),
        lengths.tolist(),
        prompt_len,
        group_size,
    )


class Policy(NamedTuple):
    backbone: torch.nn.Module
    head: torch.Tensor
    params: list[torch.nn.Parameter]
    init: list[torch.Tensor]
    vocab: int


def build_lora_policy(name: str, dtype: torch.dtype) -> Policy:
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa", device_map="cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not HALO.packed_sdpa.ensure_per_document_sdpa(model.config, "sdpa"):
        raise SystemExit(f"{name} does not run the per-document sdpa dispatch")
    torch.manual_seed(0)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(model, lora).train()
    inner = peft_model.base_model.model
    params = [p for p in peft_model.parameters() if p.requires_grad]
    return Policy(
        inner.model, inner.lm_head.weight, params, [p.detach().clone() for p in params], model.config.vocab_size
    )


def restore_init(policy: Policy) -> None:
    with torch.no_grad():
        for param, value in zip(policy.params, policy.init, strict=True):
            param.copy_(value)
            param.grad = None


def _chunk_logps(hidden: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    logits = F.linear(hidden, weight)
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    return logits.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def completion_logps(hidden: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Log-probs of ``targets`` from their hidden states, a checkpointed chunk of logits at a time."""
    chunks = zip(hidden.split(CHUNK_ROWS), targets.split(CHUNK_ROWS), strict=True)
    return torch.cat([checkpoint(_chunk_logps, h, t, weight, use_reentrant=False) for h, t in chunks])


def score(backbone: torch.nn.Module, head: torch.Tensor, batch: Batch, mode: str) -> tuple[torch.Tensor, int]:
    """Log-probs of every real completion token, row after row, and the tokens the backbone ran."""
    prompt_len, lengths = batch.prompt_len, batch.lengths
    if mode == "padded":
        hidden = backbone(input_ids=batch.ids, attention_mask=batch.mask, use_cache=False).last_hidden_state
        hidden = torch.cat([hidden[i, prompt_len - 1 : prompt_len - 1 + n] for i, n in enumerate(lengths)])
        return completion_logps(hidden, batch.targets, head), batch.ids.numel()
    spans = [(0, prompt_len + n) for n in lengths]
    packed, sdpa = HALO.packed_forward, HALO.packed_sdpa
    if mode == "replicated":
        markers = HALO.segment_markers.SegmentMarkers(cu_seq_lens=True)
        rows = packed.build_packed_rows(batch.ids, spans, lengths, markers)
        sdpa.attach_document_bounds(rows.kwargs["cu_seq_lens_q"], (0, *accumulate(hi - lo for lo, hi in spans)))
    else:
        groups = packed.shared_prompt_groups(batch.prompt_ids, spans, lengths)
        rows = packed.build_shared_prompt_rows(batch.ids, spans, lengths, groups, prompt_len)
    hidden = backbone(
        input_ids=rows.input_ids,
        attention_mask=None,
        position_ids=rows.position_ids,
        use_cache=False,
        **rows.kwargs,
    ).last_hidden_state[0, rows.hidden_index]
    return completion_logps(hidden, batch.targets, head), rows.input_ids.numel()


def policy_loss(logps: torch.Tensor, batch: Batch) -> torch.Tensor:
    """Token-mean policy gradient, so the loss value moves with the log-probs."""
    advantages = batch.advantages.repeat_interleave(torch.tensor(batch.lengths, device=logps.device))
    return -(advantages * logps).sum() / logps.numel()


class Trainer:
    """AdamW over the LoRA parameters, with loss scaling on float16."""

    def __init__(self, policy: Policy, dtype: torch.dtype, lr: float = 1e-4):
        self.policy, self.dtype = policy, dtype
        self.optimizer = torch.optim.AdamW(policy.params, lr=lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    def step(self, batch: Batch, mode: str) -> tuple[torch.Tensor, torch.Tensor, int]:
        with torch.autocast("cuda", dtype=self.dtype):
            logps, tokens = score(self.policy.backbone, self.policy.head, batch, mode)
        loss = policy_loss(logps, batch)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        return loss.detach(), logps.detach().mean(), tokens


def release() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def gib(nbytes: int) -> float:
    return round(nbytes / 2**30, 3)


def time_mode(policy: Policy, batches: list[Batch], mode: str, dtype: torch.dtype) -> dict:
    """``batches[0]`` warms the kernels up; the rest are timed."""
    restore_init(policy)
    trainer = Trainer(policy, dtype)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, tokens = [], []
    try:
        for batch in batches:
            start = time.perf_counter()
            *_, ran = trainer.step(batch, mode)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
            tokens.append(ran)
    except torch.OutOfMemoryError:
        times = None
    peak = gib(torch.cuda.max_memory_allocated())
    del trainer
    release()
    if times is None:
        return {"oom": True, "peak_gib": peak}
    return {
        "step_ms": round(statistics.median(times[1:]), 1),
        "steps_ms": [round(t, 1) for t in times[1:]],
        "query_tokens": round(statistics.mean(tokens[1:])),
        "peak_gib": peak,
    }


def timing_stage(policy: Policy, dtype: torch.dtype, args) -> list[dict]:
    results = []
    for group_size in args.groups:
        for prompt_len in args.prompts:
            batches = [
                make_batch(args.seed + i, 1, group_size, prompt_len, args.comp_len, policy.vocab)
                for i in range(args.repeats + 1)
            ]
            point = {"group_size": group_size, "prompt_len": prompt_len, "comp_len": args.comp_len}
            point["modes"] = {mode: time_mode(policy, batches, mode, dtype) for mode in MODES}
            modes = point["modes"]
            if all("step_ms" in modes[mode] for mode in MODES):
                tokens = {mode: modes[mode]["query_tokens"] for mode in MODES}
                point["query_tokens"] = tokens
                point["query_token_reduction"] = {
                    "shared_vs_padded": round(1 - tokens["shared"] / tokens["padded"], 4),
                    "shared_vs_replicated": round(1 - tokens["shared"] / tokens["replicated"], 4),
                }
                ms = {mode: modes[mode]["step_ms"] for mode in MODES}
                point["speedup"] = {
                    "shared_vs_padded": round(ms["padded"] / ms["shared"], 3),
                    "shared_vs_replicated": round(ms["replicated"] / ms["shared"], 3),
                    "replicated_vs_padded": round(ms["padded"] / ms["replicated"], 3),
                }
            log(f"timing {point}")
            results.append(point)
    return results


def max_batch_stage(policy: Policy, dtype: torch.dtype, args) -> dict:
    """Largest micro-batch of whole groups that completes one training step, per mode."""
    group_size, prompt_len = min(args.groups), min(args.prompts)
    found = {}
    for mode in MODES:
        restore_init(policy)
        trainer = Trainer(policy, dtype)
        best, hit_oom = 0, False
        for groups in (k for k in PROBE_GROUPS if k <= args.probe_cap):
            batch = make_batch(args.seed, groups, group_size, prompt_len, args.comp_len, policy.vocab)
            try:
                trainer.step(batch, mode)
                torch.cuda.synchronize()
                best = groups
            except torch.OutOfMemoryError:
                hit_oom = True
            del batch
            release()
            if hit_oom:
                break
        del trainer
        release()
        found[mode] = {"max_groups": best, "max_rows": best * group_size, "hit_oom": hit_oom}
        log(f"maxbatch {mode} {found[mode]}")
    return {"group_size": group_size, "prompt_len": prompt_len, "comp_len": args.comp_len, "modes": found}


def parity_stage(policy: Policy, dtype: torch.dtype, args) -> dict:
    """``--parity-steps`` training steps on the shared-prompt layout. Before each update the same batch is also scored
    in the other two layouts at the same weights, so the gap per step is the layout's alone: runs trained
    apart through float16 drift into other trajectories on their own."""
    group_size, prompt_len = min(args.groups), min(args.prompts)
    restore_init(policy)
    trainer = Trainer(policy, dtype)
    curves = {mode: {"loss": [], "mean_logp": []} for mode in MODES}
    for step in range(args.parity_steps):
        batch = make_batch(args.seed + step, 1, group_size, prompt_len, args.comp_len, policy.vocab)
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            for mode in ("padded", "replicated"):
                logps, _ = score(policy.backbone, policy.head, batch, mode)
                curves[mode]["loss"].append(policy_loss(logps, batch).item())
                curves[mode]["mean_logp"].append(logps.mean().item())
        loss, mean_logp, _ = trainer.step(batch, "shared")
        curves["shared"]["loss"].append(loss.item())
        curves["shared"]["mean_logp"].append(mean_logp.item())
    del trainer
    release()

    def gap(mode: str, key: str) -> dict:
        diffs = [abs(x - y) for x, y in zip(curves["shared"][key], curves[mode][key], strict=True)]
        return {"max_abs": max(diffs), "mean_abs": statistics.mean(diffs), "step1_abs": diffs[0]}

    return {
        "group_size": group_size,
        "prompt_len": prompt_len,
        "comp_len": args.comp_len,
        "steps": args.parity_steps,
        "trained_mode": "shared",
        "diff": {
            f"shared_vs_{mode}": {key: gap(mode, key) for key in ("loss", "mean_logp")}
            for mode in ("replicated", "padded")
        },
        "mean_logp_range": [min(curves["shared"]["mean_logp"]), max(curves["shared"]["mean_logp"])],
        "curves": curves,
    }


def routing_layouts(batch: Batch) -> dict[str, torch.Tensor]:
    """For each layout, the position of every replicated token in it: a prompt token in the shared layout is the group's
    one prompt token, a completion token its row's slot after the prompt; the padded layout is row-major."""
    prompt_len, lengths = batch.prompt_len, batch.lengths
    width = batch.ids.size(1)
    starts = [prompt_len + sum(lengths[:i]) for i in range(len(lengths))]
    shared = [
        torch.cat([torch.arange(prompt_len), start + torch.arange(n)])
        for start, n in zip(starts, lengths, strict=True)
    ]
    padded = [row * width + torch.arange(prompt_len + n) for row, n in enumerate(lengths)]
    return {"shared": torch.cat(shared).cuda(), "padded": torch.cat(padded).cuda()}


def routing_difference(reference, other, layer: int, index: torch.Tensor, top_k: int) -> tuple[int, int, float, float]:
    """Tokens whose top-k expert set differs from the reference's, the tokens compared, the largest router logit gap,
    and the largest reference margin between its k-th and (k+1)-th expert among the tokens that flipped."""
    ref_indices, ref_logits = reference[2][layer], reference[3][layer]
    indices, logits = other[2][layer][index], other[3][layer][index]
    flipped = (ref_indices.sort(dim=-1).values != indices.sort(dim=-1).values).any(dim=-1)
    top = ref_logits.double().topk(top_k + 1, dim=-1).values
    margin = (top[:, top_k - 1] - top[:, top_k])[flipped]
    gap = float((ref_logits - logits).abs().max())
    return int(flipped.sum()), ref_indices.size(0), gap, float(margin.max()) if margin.numel() else 0.0


def _norm_in_input_dtype(self, hidden_states):
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))


@contextmanager
def input_dtype_norms():
    """The stock norm upcasts to float32, which would turn two layouts' float64 rounding differences into float32 steps."""
    stock = Qwen3MoeRMSNorm.forward
    Qwen3MoeRMSNorm.forward = _norm_in_input_dtype
    try:
        yield
    finally:
        Qwen3MoeRMSNorm.forward = stock


def moe_run(precision: str, dtype: torch.dtype, args) -> dict:
    """``--moe-steps`` forward, backward and optimizer steps of a scaled Qwen3 MoE under activation checkpointing, each
    batch scored with every row packed whole and with the group's prompt packed once, comparing the top-k experts
    every router picks for every token."""
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=32000,
        hidden_size=512,
        intermediate_size=1024,
        moe_intermediate_size=256,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        num_experts=16,
        num_experts_per_tok=4,
        decoder_sparse_step=1,
        tie_word_embeddings=True,
        max_position_embeddings=4096,
    )
    config._experts_implementation = "eager"
    config._attn_implementation = "sdpa"
    model = Qwen3MoeForCausalLM(config).cuda().train()
    if precision == "fp64":
        model.double()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    sdpa = HALO.packed_sdpa
    sdpa._PER_DOCUMENT_SDPA_MODEL_TYPES = sdpa._PER_DOCUMENT_SDPA_MODEL_TYPES | {"qwen3_moe"}
    if not sdpa.ensure_per_document_sdpa(config, "sdpa"):
        raise SystemExit("the MoE config does not run the per-document sdpa dispatch")
    layers = model.model.layers
    captured = {"on": False, "indices": {}, "logits": {}}

    def hook_for(layer_index):
        def hook(module, inputs, output):
            if captured["on"]:
                captured["logits"][layer_index] = output[0].detach().clone()
                captured["indices"][layer_index] = output[2].detach().clone()

        return hook

    for index, layer in enumerate(layers):
        layer.mlp.gate.register_forward_hook(hook_for(index))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    scale = LOSS_SCALE if precision == "autocast" and dtype == torch.float16 else 1.0
    totals = {
        layout: {"flips": 0, "decisions": 0, "logit_gap": 0.0, "flipped_margin": 0.0}
        for layout in ("shared", "padded")
    }
    grad_gap = loss_gap = 0.0
    for step in range(args.moe_steps):
        batch = make_batch(args.seed + step, 1, args.moe_group_size, args.moe_prompt, args.moe_comp, config.vocab_size)
        runs = {}
        for mode in ("replicated", "shared", "padded"):
            captured["indices"], captured["logits"], captured["on"] = {}, {}, True
            with (
                torch.autocast("cuda", dtype=dtype, enabled=precision == "autocast"),
                torch.set_grad_enabled(mode != "padded"),
            ):
                logps, _ = score(model.model, model.lm_head.weight, batch, mode)
                loss = policy_loss(logps, batch)
            captured["on"] = False
            grad = None
            if mode != "padded":
                (loss * scale).backward()
                grad = torch.cat([p.grad.double().flatten() for p in params]) / scale
            runs[mode] = (loss.item(), grad, captured["indices"], captured["logits"])
            if mode == "replicated":
                optimizer.zero_grad(set_to_none=True)
        for layout, index in routing_layouts(batch).items():
            tally = totals[layout]
            for layer in range(len(layers)):
                flipped, size, gap, margin = routing_difference(
                    runs["replicated"], runs[layout], layer, index, config.num_experts_per_tok
                )
                tally["flips"] += flipped
                tally["decisions"] += size
                tally["logit_gap"] = max(tally["logit_gap"], gap)
                tally["flipped_margin"] = max(tally["flipped_margin"], margin)
        rep_grad, shared_grad = runs["replicated"][1], runs["shared"][1]
        grad_gap = max(grad_gap, float((rep_grad - shared_grad).norm() / rep_grad.norm()))
        loss_gap = max(loss_gap, abs(runs["replicated"][0] - runs["shared"][0]))
        for param in params:
            param.grad = param.grad / scale
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    result = {
        "precision": str(dtype).removeprefix("torch.") if precision == "autocast" else precision,
        "steps": args.moe_steps,
        "layers": len(layers),
        "experts": config.num_experts,
        "top_k": config.num_experts_per_tok,
        "rows_per_step": args.moe_group_size,
        "prompt_len": args.moe_prompt,
        "router_decisions": totals["shared"]["decisions"],
        "expert_set_flips": totals["shared"]["flips"],
        "router_logit_max_abs_diff": totals["shared"]["logit_gap"],
        "flipped_token_margin_max": totals["shared"]["flipped_margin"],
        "grad_rel_diff_max": grad_gap,
        "loss_max_abs_diff": loss_gap,
        "control_padded_vs_replicated": {
            "expert_set_flips": totals["padded"]["flips"],
            "router_decisions": totals["padded"]["decisions"],
            "router_logit_max_abs_diff": totals["padded"]["logit_gap"],
            "flipped_token_margin_max": totals["padded"]["flipped_margin"],
        },
    }
    del model, optimizer
    release()
    log(f"moe {result}")
    return result


def ints(text: str) -> list[int]:
    return [int(part) for part in text.split(",")]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="Qwen/Qwen3-1.7B", help="comma separated Hub ids")
    parser.add_argument("--stages", default="timing,maxbatch,parity,moe")
    parser.add_argument("--groups", type=ints, default=[4, 8], help="completions per prompt")
    parser.add_argument("--prompts", type=ints, default=[1024, 1536])
    parser.add_argument("--comp-len", type=int, default=256, help="completion cap; lengths run from half of it to it")
    parser.add_argument("--repeats", type=int, default=3, help="timed steps per point, after one warm-up")
    parser.add_argument("--parity-steps", type=int, default=50)
    parser.add_argument("--probe-cap", type=int, default=32, help="most groups a max-batch probe tries")
    parser.add_argument("--moe-steps", type=int, default=50)
    parser.add_argument("--moe-group-size", type=int, default=4)
    parser.add_argument("--moe-prompt", type=int, default=256)
    parser.add_argument("--moe-comp", type=int, default=64)
    parser.add_argument("--dtype", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    major, _ = torch.cuda.get_device_capability()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.dtype) or (
        torch.bfloat16 if major >= 8 else torch.float16
    )
    stages = args.stages.split(",")
    result = {
        "gpu": torch.cuda.get_device_name(),
        "gpu_memory_gib": gib(torch.cuda.get_device_properties(0).total_memory),
        "dtype": str(dtype).removeprefix("torch."),
        "torch": torch.__version__,
        "args": vars(args),
        "models": {},
    }
    out = Path(args.out)

    def save() -> None:
        out.write_text(json.dumps(result, indent=1))

    for name in args.models.split(",") if {"timing", "maxbatch", "parity"} & set(stages) else []:
        log(f"model {name}")
        policy = build_lora_policy(name, dtype)
        entry = result["models"][name] = {}
        for stage, run in (("timing", timing_stage), ("maxbatch", max_batch_stage), ("parity", parity_stage)):
            if stage in stages:
                entry[stage] = run(policy, dtype, args)
                save()
        del policy
        release()
    if "moe" in stages:
        result["moe"] = []
        for precision in ("fp64", "fp32", "autocast"):
            with input_dtype_norms() if precision == "fp64" else nullcontext():
                result["moe"].append(moe_run(precision, dtype, args))
        save()
    save()


if __name__ == "__main__":
    main()
