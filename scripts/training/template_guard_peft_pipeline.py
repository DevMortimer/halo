#!/usr/bin/env python3
"""TemplateGuard (ft-hf) PEFT pipeline: SFT + offline GRPO on one 8 GB GPU (run on an RTX 3060 Ti), clean BF16 LoRA export.

Subcommands:
  calibrate  - Run Base Qwen/Qwen3-4B-Instruct-2507 on 30 held-out tasks (6/family)
  mine       - Mine 250 real-rollout Offline GRPO groups from Base Qwen3-4B-Instruct-2507
  train      - Stage 1 SFT + Stage 2 Offline GRPO (r=32, alpha=64 QLoRA -> clean BF16 PEFT export)
  eval       - Matched 3-seed Base vs Trained eval (450 held-out + 90 fresh-999 + 200 GSM8K)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from safetensors.torch import load_file as safetensors_load, save_file as safetensors_save
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PKG_DIR = Path(__file__).resolve().parents[2] / "warden_v2_halo" / "template_guard"
sys.path.insert(0, str(PKG_DIR))

from verifier import make_structured_negatives, verify_template

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_GSM8K_SYS = (
    "You are a careful math problem solver. Solve the problem step by step and write "
    "the final numeric answer on the last line in the exact format: #### <integer>"
)
_HASH_NUM_RE = re.compile(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def load_nf4_base(for_training: bool = False) -> tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        local_files_only=True,
        quantization_config=bnb_cfg,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    if for_training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False
    else:
        model.eval()
    return model, tok


def format_prompt_text(tok: Any, messages: list[dict[str, str]]) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def generate_batch(
    model: Any,
    tok: Any,
    prompts: list[list[dict[str, str]]],
    *,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float = 0.95,
    seed: int = 42,
) -> list[tuple[str, int]]:
    """Batched generation returning (decoded_text, completion_token_count)."""
    old_side = tok.padding_side
    tok.padding_side = "left"
    model.eval()
    was_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    do_sample = temperature > 0.0
    all_texts = [format_prompt_text(tok, m) for m in prompts]
    # Length-sorted chunks cut left-padding waste; same prompts give the same chunks in every arm.
    order = sorted(range(len(prompts)), key=lambda j: len(tok(all_texts[j], add_special_tokens=False)["input_ids"]))
    outputs: list[tuple[str, int] | None] = [None] * len(prompts)

    try:
        for i in range(0, len(order), batch_size):
            set_all_seeds(seed + i)
            idxs = order[i : i + batch_size]
            chunk = idxs
            texts = [all_texts[j] for j in idxs]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=3072).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tok.pad_token_id,
                "eos_token_id": tok.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            gen = model.generate(**enc, **gen_kwargs)
            for b in range(len(chunk)):
                new_ids = gen[b, in_len:].tolist()
                # Trim padding/eos tail
                while new_ids and new_ids[-1] in (tok.pad_token_id, tok.eos_token_id):
                    new_ids.pop()
                decoded = tok.decode(new_ids, skip_special_tokens=True)
                outputs[idxs[b]] = (decoded, len(new_ids))
    finally:
        tok.padding_side = old_side
        model.config.use_cache = was_cache
    return outputs


def score_tasks_with_model(
    model: Any,
    tok: Any,
    tasks: list[dict[str, Any]],
    *,
    seeds: list[int],
    temperature: float,
    max_new_tokens: int,
    batch_size: int,
    label: str,
) -> dict[str, Any]:
    t0 = time.time()
    episodes: list[dict[str, Any]] = []
    prompts = [t["prompt"] for t in tasks]

    for seed in seeds:
        gens = generate_batch(
            model,
            tok,
            prompts,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
        )
        for task, (text, n_toks) in zip(tasks, gens):
            vr = verify_template(task, text)
            episodes.append(
                {
                    "task_id": task["task_id"],
                    "family": task["family"],
                    "seed": seed,
                    "passed": vr.passed,
                    "reward": vr.reward,
                    "s_syntax": vr.s_syntax,
                    "s_basic": vr.s_basic,
                    "s_multi": vr.s_multi,
                    "s_mask": vr.s_mask,
                    "s_adv": vr.s_adv,
                    "elapsed_ms": round(vr.elapsed_ms, 3),
                    "completion_tokens": n_toks,
                    "failure_reasons": vr.failure_reasons[:3],
                }
            )
        n_s = sum(1 for e in episodes if e["seed"] == seed and e["passed"])
        m_r = statistics.mean(e["reward"] for e in episodes if e["seed"] == seed)
        print(
            f"  [{label}] seed={seed} pass={n_s}/{len(tasks)} ({100.0*n_s/len(tasks):.1f}%) mean_rew={m_r:.4f} elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    n_ep = len(episodes)
    n_pass = sum(1 for e in episodes if e["passed"])
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for e in episodes:
        by_fam.setdefault(e["family"], []).append(e)

    per_family = {
        fam: {
            "n": len(rows),
            "passed": sum(1 for r in rows if r["passed"]),
            "pass_rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4),
            "mean_reward": round(statistics.mean(r["reward"] for r in rows), 4),
        }
        for fam, rows in sorted(by_fam.items())
    }
    return {
        "label": label,
        "model": MODEL_ID,
        "revision": MODEL_REV,
        "seeds": seeds,
        "temperature": temperature,
        "n_tasks": len(tasks),
        "n_episodes": n_ep,
        "passed": n_pass,
        "pass_rate": round(n_pass / max(1, n_ep), 4),
        "pass_rate_ci95": wilson_ci(n_pass, n_ep),
        "template_guard_mean_reward": round(statistics.mean(e["reward"] for e in episodes), 4),
        "template_guard_pass_rate": round(n_pass / max(1, n_ep), 4),
        "s_syntax_mean": round(statistics.mean(e["s_syntax"] for e in episodes), 4),
        "s_basic_mean": round(statistics.mean(e["s_basic"] for e in episodes), 4),
        "s_multi_mean": round(statistics.mean(e["s_multi"] for e in episodes), 4),
        "s_mask_mean": round(statistics.mean(e["s_mask"] for e in episodes), 4),
        "s_adv_mean": round(statistics.mean(e["s_adv"] for e in episodes), 4),
        "mean_completion_tokens": round(statistics.mean(e["completion_tokens"] for e in episodes), 2),
        "verifier_median_ms": round(statistics.median(e["elapsed_ms"] for e in episodes), 3),
        "wall_seconds": round(time.time() - t0, 2),
        "errors": 0,
        "per_family": per_family,
        "episodes": episodes,
    }


def cmd_calibrate(args: argparse.Namespace) -> None:
    heldout = load_jsonl(args.data_dir / "eval_heldout.jsonl")
    # Stratified 6 per held-out family = 30 tasks
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in heldout:
        by_fam.setdefault(t["family"], []).append(t)
    sample = [t for fam in sorted(by_fam) for t in by_fam[fam][: args.per_family]]

    model, tok = load_nf4_base(for_training=False)
    try:
        res = score_tasks_with_model(
            model,
            tok,
            sample,
            seeds=[42],
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            label="base_calibrate_30",
        )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    out_path = args.data_dir / "base_baseline_30.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[CALIBRATE] pass={res['passed']}/{res['n_episodes']} ({100.0*res['pass_rate']:.1f}%) "
        f"mean_reward={res['template_guard_mean_reward']:.4f} "
        f"tiers=(syn={res['s_syntax_mean']:.2f}, bas={res['s_basic_mean']:.2f}, mul={res['s_multi_mean']:.2f}, msk={res['s_mask_mean']:.2f}, adv={res['s_adv_mean']:.2f}) "
        f"vram_peak={torch.cuda.max_memory_allocated()/1048576:.0f}MiB"
    )
    for fam, st in res["per_family"].items():
        print(f"  {fam:32s}: {st['passed']}/{st['n']} ({100.0*st['pass_rate']:5.1f}%) rew={st['mean_reward']:.3f}")


def cmd_mine(args: argparse.Namespace) -> None:
    tasks = load_jsonl(args.data_dir / "grpo_tasks.jsonl")
    model, tok = load_nf4_base(for_training=False)
    t0 = time.time()
    per_task_live: list[list[tuple[str, float, str]]] = [[] for _ in tasks]
    prompts = [t["prompt"] for t in tasks]
    temps = [0.7, 0.85, 1.0][: args.live_k]

    try:
        for k_idx, temp in enumerate(temps):
            gens = generate_batch(
                model,
                tok,
                prompts,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                temperature=temp,
                seed=5000 + k_idx * 1000,
            )
            hits = 0
            for idx, (task, (text, _)) in enumerate(zip(tasks, gens)):
                if not text.strip():
                    continue
                vr = verify_template(task, text)
                if vr.passed:
                    hits += 1
                per_task_live[idx].append((text, vr.reward, f"base_live_k{k_idx}"))
            print(f"  [MINE] k={k_idx} temp={temp} live_pass={hits}/{len(tasks)} elapsed={time.time()-t0:.1f}s", flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    groups: list[dict[str, Any]] = []
    live_kept = 0
    gold_kept = 0
    neg_kept = 0
    for task, samples in zip(tasks, per_task_live):
        seen: set[str] = set()
        uniq_live: list[tuple[str, float, str]] = []
        for txt, rew, src in samples:
            if txt not in seen:
                seen.add(txt)
                uniq_live.append((txt, rew, src))

        chosen: list[tuple[str, float, str]] = []
        gold_txt = task["gold_completion"]
        has_pass = any(r == 1.0 for _, r, _ in uniq_live)
        has_fail = any(r < 1.0 for _, r, _ in uniq_live)

        if has_pass and has_fail:
            chosen.extend(uniq_live[:4])
        elif not has_pass:
            chosen.append((gold_txt, 1.0, "gold"))
            seen.add(gold_txt)
            chosen.extend(uniq_live[:3])
        else:
            chosen.extend(uniq_live[:2])

        if len(chosen) < 4 or not any(r < 1.0 for _, r, _ in chosen):
            for n_txt, n_rew, n_src in make_structured_negatives(task):
                if len(chosen) >= 4 and any(r < 1.0 for _, r, _ in chosen):
                    break
                if n_txt not in seen:
                    seen.add(n_txt)
                    chosen.append((n_txt, n_rew, n_src))

        if not any(r == 1.0 for _, r, _ in chosen):
            chosen[0] = (gold_txt, 1.0, "gold")

        chosen = chosen[:4]
        rewards = [round(float(r), 6) for _, r, _ in chosen]
        assert len(chosen) == 4 and max(rewards) == 1.0 and min(rewards) < 1.0, (
            f"Degenerate group on {task['task_id']}: {rewards}"
        )
        for _, _, s in chosen:
            if s.startswith("base_live_"):
                live_kept += 1
            elif s == "gold":
                gold_kept += 1
            else:
                neg_kept += 1

        groups.append(
            {
                "task_id": task["task_id"],
                "family": task["family"],
                "protocol_tokens": task["protocol_tokens"],
                "prompt_hash": task["prompt_hash"],
                "prompt": task["prompt"],
                "completions": [[{"role": "assistant", "content": txt}] for txt, _, _ in chosen],
                "rewards": rewards,
                "sources": [src for _, _, src in chosen],
            }
        )

    write_jsonl(args.data_dir / "offline_grpo.jsonl", groups)
    receipt = {
        "model": MODEL_ID,
        "revision": MODEL_REV,
        "groups": len(groups),
        "total_completions": len(groups) * 4,
        "live_base_rollouts_kept": live_kept,
        "gold_completions": gold_kept,
        "structured_negatives": neg_kept,
        "degenerate_groups": 0,
        "wall_seconds": round(time.time() - t0, 2),
        "cloud_cost_usd": 0.0,
    }
    (args.data_dir / "grpo_mining_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("[MINE] Complete:", json.dumps(receipt))


def export_clean_bf16_adapter(model: PeftModel, out_dir: Path) -> dict[str, Any]:
    """Export pure BF16 PEFT LoRA adapter with zero bitsandbytes/quantization metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)

    # Cast every tensor in adapter_model.safetensors to pure BF16
    st_path = out_dir / "adapter_model.safetensors"
    tensors = safetensors_load(str(st_path), device="cpu")
    bf16_tensors = {k: v.to(torch.bfloat16).contiguous() for k, v in tensors.items()}
    safetensors_save(bf16_tensors, str(st_path))

    # Sanitize adapter_config.json so zero quantization metadata leaks
    cfg_path = out_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for bad_k in list(cfg.keys()):
        if "quant" in bad_k.lower() or "bnb" in bad_k.lower():
            cfg.pop(bad_k, None)
    cfg["base_model_name_or_path"] = MODEL_ID
    cfg["revision"] = MODEL_REV
    cfg["inference_mode"] = True
    cfg["peft_type"] = "LORA"
    cfg["r"] = 32
    cfg["lora_alpha"] = 64
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    return {
        "adapter_dir": str(out_dir),
        "num_tensors": len(bf16_tensors),
        "dtypes": sorted({str(v.dtype) for v in bf16_tensors.values()}),
        "bytes": st_path.stat().st_size,
        "r": cfg["r"],
        "lora_alpha": cfg["lora_alpha"],
        "revision": cfg["revision"],
    }


def _tokenize_sft_example(tok: Any, messages: list[dict[str, str]], max_len: int) -> tuple[list[int], list[int]]:
    prompt_txt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_txt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_ids = tok(prompt_txt, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_txt, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[min(len(prompt_ids), len(full_ids)) :]
    return full_ids, labels


def _completion_start(labels: list[int]) -> int:
    return next(i for i, lb in enumerate(labels) if lb != -100)


def _completion_logits(model: Any, input_ids: torch.Tensor, start: int) -> torch.Tensor:
    """Logits (1, L-start, V) predicting ids[start:]; skips the vocab projection over the prompt (151k-wide, 8 GB GPU)."""
    keep = input_ids.shape[1] - start + 1
    return model(input_ids=input_ids, logits_to_keep=keep).logits[:, :-1, :]


def _completion_logprobs(model: Any, input_ids: torch.Tensor, start: int) -> torch.Tensor:
    logits = _completion_logits(model, input_ids, start).float()
    tgt = input_ids[:, start:]
    return torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)


def cmd_train(args: argparse.Namespace) -> None:
    import bitsandbytes as bnb

    assert args.sft_bs == 1, "completion-only logits path assumes batch size 1"
    set_all_seeds(42)
    t0 = time.time()
    sft_rows = load_jsonl(args.data_dir / "sft.jsonl")
    grpo_rows = load_jsonl(args.data_dir / "offline_grpo.jsonl")
    val_tasks = load_jsonl(args.data_dir / "val_train_seed777.jsonl")

    base, tok = load_nf4_base(for_training=True)
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    # Pre-tokenize SFT dataset (completions-only loss)
    sft_items = [_tokenize_sft_example(tok, r["messages"], args.max_seq_len) for r in sft_rows]
    print(f"[TRAIN] SFT tokenized: {len(sft_items)} rows, max_len={max(len(x[0]) for x in sft_items)}", flush=True)

    # --- Stage 1: Completions-Only SFT ---
    sft_steps_per_epoch = math.ceil(len(sft_items) / (args.sft_bs * args.sft_accum))
    total_sft_steps = sft_steps_per_epoch * args.sft_epochs
    opt = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.sft_lr, weight_decay=0.01)

    def _lr_for_step(step: int, total: int, base_lr: float) -> float:
        warmup = max(2, int(0.08 * total))
        if step < warmup:
            return base_lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sft_logs: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    best_val_reward = -1.0
    best_stage_name = ""
    best_dir = args.out_dir / "best_adapter"
    sft_dir = args.out_dir / "stage1_sft_adapter"

    global_step = 0
    for ep in range(args.sft_epochs):
        model.train()
        order = list(range(len(sft_items)))
        random.Random(42 + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro = 0
        for idx in range(0, len(order), args.sft_bs):
            batch_ids = [sft_items[j][0] for j in order[idx : idx + args.sft_bs]]
            batch_lbl = [sft_items[j][1] for j in order[idx : idx + args.sft_bs]]
            in_t = torch.tensor(batch_ids, dtype=torch.long, device="cuda")
            start = _completion_start(batch_lbl[0])
            nll = -_completion_logprobs(model, in_t, start).mean()
            (nll / args.sft_accum).backward()
            accum_loss += float(nll.detach().cpu())
            micro += 1

            if micro == args.sft_accum or idx + args.sft_bs >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr = _lr_for_step(global_step, total_sft_steps, args.sft_lr)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                mean_l = accum_loss / micro
                sft_logs.append({"stage": "sft", "epoch": ep + 1, "step": global_step, "loss": round(mean_l, 4), "lr": round(cur_lr, 7)})
                if global_step % 15 == 0 or global_step == 1 or global_step == total_sft_steps:
                    print(f"  [SFT] ep={ep+1} step={global_step}/{total_sft_steps} loss={mean_l:.4f} lr={cur_lr:.2e} t={time.time()-t0:.1f}s", flush=True)
                accum_loss = 0.0
                micro = 0

        export_clean_bf16_adapter(model, args.out_dir / f"sft_ep{ep+1}_adapter")
        opt.zero_grad(set_to_none=True)
        model.eval()
        gc.collect()
        torch.cuda.empty_cache()
        # Evaluate on disjoint train-family val_train_seed777 (zero held-out peeking!)
        val_res = score_tasks_with_model(
            model, tok, val_tasks, seeds=[42], temperature=0.0, max_new_tokens=960, batch_size=2, label=f"val_sft_ep{ep+1}"
        )
        val_entry = {
            "checkpoint": f"sft_ep{ep+1}",
            "val_pass_rate": val_res["pass_rate"],
            "val_mean_reward": val_res["template_guard_mean_reward"],
            "passed": val_res["passed"],
            "n_tasks": val_res["n_tasks"],
        }
        val_history.append(val_entry)
        if val_res["template_guard_mean_reward"] > best_val_reward:
            best_val_reward = val_res["template_guard_mean_reward"]
            best_stage_name = f"sft_ep{ep+1}"
            export_clean_bf16_adapter(model, best_dir)

    export_clean_bf16_adapter(model, sft_dir)

    # --- Stage 2: Offline GRPO (Advantage-weighted policy gradient + exact KL to base via disable_adapter) ---
    grpo_logs: list[dict[str, Any]] = []
    if args.grpo_steps > 0:
        opt_rl = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.grpo_lr, weight_decay=0.01)
        order_g = list(range(len(grpo_rows)))
        random.Random(137).shuffle(order_g)
        total_rl = min(args.grpo_steps, math.ceil(len(order_g) / args.grpo_accum))
        model.train()
        opt_rl.zero_grad(set_to_none=True)
        rl_step = 0
        micro_g = 0
        accum_rl_loss = 0.0
        accum_kl = 0.0

        for g_idx in order_g:
            if rl_step >= total_rl:
                break
            grp = grpo_rows[g_idx]
            rewards = grp["rewards"]
            r_mean = statistics.mean(rewards)
            r_std = statistics.pstdev(rewards) + 1e-6
            advs = [(r - r_mean) / r_std for r in rewards]

            # Process each completion in the group (4 completions)
            grp_loss_val = 0.0
            grp_kl_val = 0.0
            for comp, adv in zip(grp["completions"], advs):
                full_msgs = grp["prompt"] + comp
                ids, lbls = _tokenize_sft_example(tok, full_msgs, args.max_seq_len)
                start = _completion_start(lbls)
                if len(ids) - start < 4:
                    continue
                in_t = torch.tensor([ids], dtype=torch.long, device="cuda")
                n_tok = float(len(ids) - start)

                with torch.no_grad():
                    with model.disable_adapter():
                        ref_lp = _completion_logprobs(model, in_t, start)
                pol_lp = _completion_logprobs(model, in_t, start)

                # Per-token ratio vs the frozen base (offline data), clipped surrogate + Schulman k3 KL
                log_ratio = (pol_lp - ref_lp).clamp(-4.0, 4.0)
                ratio = torch.exp(log_ratio)
                clipped = torch.clamp(ratio, 0.8, 1.28)
                pg_loss = -torch.minimum(ratio * adv, clipped * adv)
                kl = torch.exp(-log_ratio) - 1.0 + log_ratio
                loss_c = (pg_loss.sum() / n_tok + args.kl_beta * (kl.sum() / n_tok)) / (4.0 * args.grpo_accum)
                loss_c.backward()
                grp_loss_val += float(loss_c.detach().cpu()) * args.grpo_accum
                grp_kl_val += float((kl.sum() / n_tok).detach().cpu()) / 4.0

            accum_rl_loss += grp_loss_val
            accum_kl += grp_kl_val
            micro_g += 1

            if micro_g == args.grpo_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr = _lr_for_step(rl_step, total_rl, args.grpo_lr)
                for pg in opt_rl.param_groups:
                    pg["lr"] = cur_lr
                opt_rl.step()
                opt_rl.zero_grad(set_to_none=True)
                rl_step += 1
                grpo_logs.append(
                    {
                        "stage": "offline_grpo",
                        "step": rl_step,
                        "loss": round(accum_rl_loss / micro_g, 5),
                        "kl": round(accum_kl / micro_g, 5),
                        "lr": round(cur_lr, 7),
                    }
                )
                if rl_step % 10 == 0 or rl_step == 1 or rl_step == total_rl:
                    print(
                        f"  [GRPO] step={rl_step}/{total_rl} loss={accum_rl_loss/micro_g:.5f} kl={accum_kl/micro_g:.5f} t={time.time()-t0:.1f}s",
                        flush=True,
                    )
                accum_rl_loss = 0.0
                accum_kl = 0.0
                micro_g = 0

        export_clean_bf16_adapter(model, args.out_dir / "grpo_adapter")
        opt_rl.zero_grad(set_to_none=True)
        model.eval()
        gc.collect()
        torch.cuda.empty_cache()
        val_rl = score_tasks_with_model(
            model, tok, val_tasks, seeds=[42], temperature=0.0, max_new_tokens=960, batch_size=2, label="val_after_grpo"
        )
        val_history.append(
            {
                "checkpoint": "sft_plus_offline_grpo",
                "val_pass_rate": val_rl["pass_rate"],
                "val_mean_reward": val_rl["template_guard_mean_reward"],
                "passed": val_rl["passed"],
                "n_tasks": val_rl["n_tasks"],
            }
        )
        if val_rl["template_guard_mean_reward"] >= best_val_reward:
            best_val_reward = val_rl["template_guard_mean_reward"]
            best_stage_name = "sft_plus_offline_grpo"
            export_clean_bf16_adapter(model, best_dir)

    export_info = export_clean_bf16_adapter(model, args.out_dir / "final_adapter")
    peak_mib = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    wall = round(time.time() - t0, 2)

    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    val_sel = {
        "selection_split": "val_train_seed777.jsonl (30 disjoint train-family tasks; zero held-out peeking)",
        "selected_checkpoint": best_stage_name,
        "selected_val_mean_reward": best_val_reward,
        "candidates": val_history,
    }
    manifest = {
        "model": MODEL_ID,
        "revision": MODEL_REV,
        "hardware": "1x NVIDIA GeForce RTX 3060 Ti (8 GiB)",
        "cloud_cost_usd": 0.0,
        "lora_r": 32,
        "lora_alpha": 64,
        "target_modules": LORA_TARGET_MODULES,
        "sft_rows": len(sft_rows),
        "sft_epochs": args.sft_epochs,
        "sft_steps": global_step,
        "grpo_groups": len(grpo_rows),
        "grpo_steps": len(grpo_logs),
        "selected_checkpoint": best_stage_name,
        "peak_vram_mib": peak_mib,
        "wall_seconds": wall,
        "exported_adapter": export_info,
        "sft_log_tail": sft_logs[-5:],
        "grpo_log_tail": grpo_logs[-5:],
    }
    (args.out_dir / "val_selection.json").write_text(json.dumps(val_sel, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[TRAIN] Done:", json.dumps({k: manifest[k] for k in ("selected_checkpoint", "peak_vram_mib", "wall_seconds", "sft_steps", "grpo_steps")}))


def _parse_gsm8k_num(text: str) -> float | None:
    cleaned = _THINK_RE.sub("", text or "").strip()
    m = _HASH_NUM_RE.findall(cleaned)
    raw = m[-1] if m else None
    if raw is None:
        bx = _BOXED_RE.findall(cleaned)
        raw = bx[-1] if bx else None
    if raw is None:
        nums = _NUM_RE.findall(cleaned)
        raw = nums[-1] if nums else None
    if raw is None:
        return None
    s = str(raw).replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def eval_gsm8k_200(model: Any, tok: Any, *, batch_size: int, label: str) -> dict[str, Any]:
    from datasets import load_dataset

    t0 = time.time()
    ds = load_dataset("openai/gsm8k", "main", split="test[:200]")
    prompts = [
        [
            {"role": "system", "content": _GSM8K_SYS},
            {"role": "user", "content": f"{row['question'].strip()}\n\nPut the final numeric answer on the last line as: #### <integer>"},
        ]
        for row in ds
    ]
    golds = [_parse_gsm8k_num(row["answer"]) for row in ds]
    gens = generate_batch(model, tok, prompts, batch_size=batch_size, max_new_tokens=512, temperature=0.0, seed=42)
    correct = 0
    rows_out: list[dict[str, Any]] = []
    tot_toks = 0
    for idx, (gold, (txt, ntok)) in enumerate(zip(golds, gens)):
        pred = _parse_gsm8k_num(txt)
        ok = gold is not None and pred is not None and abs(pred - gold) < 1e-6
        if ok:
            correct += 1
        tot_toks += ntok
        rows_out.append({"idx": idx, "gold": gold, "pred": pred, "correct": ok, "completion_tokens": ntok})
    return {
        "label": label,
        "dataset": "openai/gsm8k test[:200]",
        "temperature": 0.0,
        "n_items": len(golds),
        "correct": correct,
        "accuracy": round(correct / len(golds), 4),
        "ci95": wilson_ci(correct, len(golds)),
        "mean_completion_tokens": round(tot_toks / len(golds), 2),
        "wall_seconds": round(time.time() - t0, 2),
        "items": rows_out,
    }


def _compare_arms(base_res: dict[str, Any], tr_res: dict[str, Any]) -> dict[str, Any]:
    b_eps = {(e["task_id"], e["seed"]): e for e in base_res["episodes"]}
    t_eps = {(e["task_id"], e["seed"]): e for e in tr_res["episodes"]}
    keys = sorted(b_eps.keys())
    n01 = sum(1 for k in keys if (not b_eps[k]["passed"]) and t_eps[k]["passed"])
    n10 = sum(1 for k in keys if b_eps[k]["passed"] and (not t_eps[k]["passed"]))
    p_val = mcnemar_exact_p(n01, n10)
    return {
        "n_episodes": len(keys),
        "base_pass_rate": base_res["pass_rate"],
        "trained_pass_rate": tr_res["pass_rate"],
        "pass_rate_delta_pp": round(100.0 * (tr_res["pass_rate"] - base_res["pass_rate"]), 2),
        "base_mean_reward": base_res["template_guard_mean_reward"],
        "trained_mean_reward": tr_res["template_guard_mean_reward"],
        "mean_reward_delta_pp": round(100.0 * (tr_res["template_guard_mean_reward"] - base_res["template_guard_mean_reward"]), 2),
        "mcnemar_base_fail_trained_pass": n01,
        "mcnemar_base_pass_trained_fail": n10,
        "mcnemar_exact_p": p_val,
        "base_tokens": base_res["mean_completion_tokens"],
        "trained_tokens": tr_res["mean_completion_tokens"],
        "per_family_delta": {
            fam: {
                "base_pass": base_res["per_family"][fam]["pass_rate"],
                "trained_pass": tr_res["per_family"][fam]["pass_rate"],
                "pass_delta_pp": round(100.0 * (tr_res["per_family"][fam]["pass_rate"] - base_res["per_family"][fam]["pass_rate"]), 2),
                "base_rew": base_res["per_family"][fam]["mean_reward"],
                "trained_rew": tr_res["per_family"][fam]["mean_reward"],
            }
            for fam in sorted(base_res["per_family"])
        },
    }


def cmd_eval(args: argparse.Namespace) -> None:
    heldout = load_jsonl(args.data_dir / "eval_heldout.jsonl")
    fresh = load_jsonl(args.data_dir / "eval_fresh_seed999.jsonl")
    seeds = [42, 137, 2026]

    base, tok = load_nf4_base(for_training=False)
    model = PeftModel.from_pretrained(base, str(args.adapter_dir), is_trainable=False)
    model.eval()
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def stage(fname: str, fn: Any) -> dict[str, Any]:
        path = args.out_dir / fname
        if path.exists():
            print(f"  [EVAL] reuse {fname}", flush=True)
            return json.loads(path.read_text(encoding="utf-8"))
        res = fn()
        path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    def score(tasks: list[dict[str, Any]], label: str) -> dict[str, Any]:
        return score_tasks_with_model(
            model, tok, tasks, seeds=seeds, temperature=0.7, max_new_tokens=960, batch_size=args.batch_size, label=label
        )

    try:
        # Base arm (disable_adapter -> same quantized weights, GPU, seeds)
        with model.disable_adapter():
            held_base = stage("ft-hf_base_3seed.json", lambda: score(heldout, "heldout_base"))
            fresh_base = stage("ft-hf_fresh_base_3seed.json", lambda: score(fresh, "fresh_base"))
            gsm_base = stage(
                "ft-hf_base_gsm8k_200.json", lambda: eval_gsm8k_200(model, tok, batch_size=args.gsm_batch_size, label="gsm8k_base")
            )
        held_tr = stage("ft-hf_trained_3seed.json", lambda: score(heldout, "heldout_trained"))
        fresh_tr = stage("ft-hf_fresh_trained_3seed.json", lambda: score(fresh, "fresh_trained"))
        gsm_tr = stage(
            "ft-hf_trained_gsm8k_200.json", lambda: eval_gsm8k_200(model, tok, batch_size=args.gsm_batch_size, label="gsm8k_trained")
        )
        peak_mib = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    finally:
        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    held_ab = _compare_arms(held_base, held_tr)
    fresh_ab = _compare_arms(fresh_base, fresh_tr)
    gsm_drift_pp = round(100.0 * (gsm_tr["accuracy"] - gsm_base["accuracy"]), 2)
    summary = {
        "model": MODEL_ID,
        "revision": MODEL_REV,
        "adapter_dir": str(args.adapter_dir),
        "hardware": "1x NVIDIA GeForce RTX 3060 Ti (8 GiB)",
        "cloud_cost_usd": 0.0,
        "peak_vram_mib": peak_mib,
        "wall_seconds": round(time.time() - t0, 2),
        "heldout_ab": held_ab,
        "fresh_ab": fresh_ab,
        "gsm8k": {
            "base_correct": gsm_base["correct"],
            "trained_correct": gsm_tr["correct"],
            "base_accuracy": gsm_base["accuracy"],
            "trained_accuracy": gsm_tr["accuracy"],
            "drift_pp": gsm_drift_pp,
        },
    }

    (args.out_dir / "ft-hf_ab_3seed.json").write_text(json.dumps(held_ab, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "ft-hf_fresh_ab_3seed.json").write_text(json.dumps(fresh_ab, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[EVAL] SUMMARY:", json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="TemplateGuard PEFT pipeline.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("--data-dir", type=Path, default=PKG_DIR)
    p_cal.add_argument("--per-family", type=int, default=6)
    p_cal.add_argument("--temperature", type=float, default=0.7)
    p_cal.add_argument("--max-new-tokens", type=int, default=960)
    p_cal.add_argument("--batch-size", type=int, default=6)

    p_mine = sub.add_parser("mine")
    p_mine.add_argument("--data-dir", type=Path, default=PKG_DIR)
    p_mine.add_argument("--live-k", type=int, default=3)
    p_mine.add_argument("--max-new-tokens", type=int, default=960)
    p_mine.add_argument("--batch-size", type=int, default=8)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--data-dir", type=Path, default=PKG_DIR)
    p_tr.add_argument("--out-dir", type=Path, default=Path("checkpoints/ft-hf-template-guard"))
    p_tr.add_argument("--max-seq-len", type=int, default=2560)
    p_tr.add_argument("--sft-epochs", type=int, default=1)
    p_tr.add_argument("--sft-bs", type=int, default=1)
    p_tr.add_argument("--sft-accum", type=int, default=8)
    p_tr.add_argument("--sft-lr", type=float, default=1.5e-4)
    p_tr.add_argument("--grpo-steps", type=int, default=40)
    p_tr.add_argument("--grpo-accum", type=int, default=4)
    p_tr.add_argument("--grpo-lr", type=float, default=1.5e-5)
    p_tr.add_argument("--kl-beta", type=float, default=0.03)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--data-dir", type=Path, default=PKG_DIR)
    p_ev.add_argument("--adapter-dir", type=Path, required=True)
    p_ev.add_argument("--out-dir", type=Path, default=Path("checkpoints/ft-hf-template-guard/eval_results"))
    p_ev.add_argument("--batch-size", type=int, default=6)
    p_ev.add_argument("--gsm-batch-size", type=int, default=8)

    args = ap.parse_args()
    if args.cmd == "calibrate":
        cmd_calibrate(args)
    elif args.cmd == "mine":
        cmd_mine(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
