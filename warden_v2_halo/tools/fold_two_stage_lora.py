#!/usr/bin/env python3
"""Fold a Stage 1 + Stage 2 LoRA pair into one exact PEFT adapter of rank r1 + r2.

Stage 2 trained on W0 + s1 * B1 @ A1, so the served weight is
W0 + s1 * B1 @ A1 + s2 * B2 @ A2 with s = alpha / r. With r_fold = r1 + r2 and
lora_alpha = r_fold (scaling 1.0):

    A_fold = cat([A1, A2], dim=0)
    B_fold = cat([s1 * B1, s2 * B2], dim=1)

A module adapted by only one stage is zero-padded to the uniform rank, which PEFT
and vLLM both load without rank_pattern.

Usage:
    fold_two_stage_lora.py --stage1 S1 --stage2 S2 --output OUT [--verify-parity] [--parity-json PATH]
        --verify-parity checks fp32 dense-delta parity (max_abs_diff < 1e-6) and writes the receipt to
        PATH, default OUT/fold_parity_receipt.json; a failed check exits non-zero before OUT is written.
    fold_two_stage_lora.py --pair STAGE1 STAGE2 OUT
    fold_two_stage_lora.py STAGED_DIR BACKUP_DIR
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ADAPTER = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
PARITY_RECEIPT = "fold_parity_receipt.json"
A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"


def resolve_adapter_dir(adapter_dir: Path) -> Path:
    """Resolve adapter_dir or its latest numeric checkpoint-<N> subdirectory."""
    if (adapter_dir / CONFIG).is_file() and (adapter_dir / ADAPTER).is_file():
        return adapter_dir
    if adapter_dir.is_dir():
        ckpts: list[tuple[int, Path]] = []
        for child in adapter_dir.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-"):
                suffix = child.name.split("-", 1)[1]
                if suffix.isdigit() and (child / CONFIG).is_file() and (child / ADAPTER).is_file():
                    ckpts.append((int(suffix), child))
        if ckpts:
            ckpts.sort(key=lambda pair: pair[0])
            return ckpts[-1][1]
    raise FileNotFoundError(
        f"{adapter_dir}: expected {CONFIG} and {ADAPTER} at root or under checkpoint-<N>/"
    )


def load_adapter(adapter_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    resolved = resolve_adapter_dir(adapter_dir)
    cfg = json.loads((resolved / CONFIG).read_text(encoding="utf-8"))
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("lora_bias"):
        raise ValueError(f"{resolved}: dora, rslora and lora_bias adapters are not foldable")
    with safe_open(str(resolved / ADAPTER), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, cfg


def scaling(cfg: dict[str, Any]) -> float:
    return float(cfg["lora_alpha"]) / float(cfg["r"])


def modules(sd: dict[str, torch.Tensor]) -> set[str]:
    bad = [k for k in sd if not k.endswith((A_SUFFIX, B_SUFFIX))]
    if bad:
        raise ValueError(f"unexpected non-LoRA tensors: {bad[:3]}")
    return {k.removesuffix(A_SUFFIX).removesuffix(B_SUFFIX) for k in sd}


def fold_state(
    sd1: dict[str, torch.Tensor], cfg1: dict[str, Any], sd2: dict[str, torch.Tensor], cfg2: dict[str, Any]
) -> dict[str, torch.Tensor]:
    r1, r2 = int(cfg1["r"]), int(cfg2["r"])
    s1, s2 = scaling(cfg1), scaling(cfg2)
    out: dict[str, torch.Tensor] = {}
    for mod in sorted(modules(sd1) | modules(sd2)):
        a1, b1 = sd1.get(mod + A_SUFFIX), sd1.get(mod + B_SUFFIX)
        a2, b2 = sd2.get(mod + A_SUFFIX), sd2.get(mod + B_SUFFIX)
        ref_a, ref_b = (a1, b1) if a1 is not None else (a2, b2)
        assert ref_a is not None and ref_b is not None
        dtype = ref_a.dtype
        if a1 is None:
            a1, b1 = ref_a.new_zeros((r1, ref_a.shape[1])), ref_b.new_zeros((ref_b.shape[0], r1))
        if a2 is None:
            a2, b2 = ref_a.new_zeros((r2, ref_a.shape[1])), ref_b.new_zeros((ref_b.shape[0], r2))
        assert b1 is not None and b2 is not None
        # Scale in fp32 and round once: exact when s is a power of two (2.0 here).
        out[mod + A_SUFFIX] = torch.cat([a1, a2], dim=0).contiguous()
        out[mod + B_SUFFIX] = torch.cat([b1.float() * s1, b2.float() * s2], dim=1).to(dtype).contiguous()
    return out


def verify_dense_delta_parity(
    sd1: dict[str, torch.Tensor],
    cfg1: dict[str, Any],
    sd2: dict[str, torch.Tensor],
    cfg2: dict[str, Any],
    folded: dict[str, torch.Tensor],
    cfg_fold: dict[str, Any],
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify max_abs_diff(|s_fold * B_fold @ A_fold - (s1 * B1 @ A1 + s2 * B2 @ A2)|) < tol across all modules."""
    s1, s2, sf = scaling(cfg1), scaling(cfg2), scaling(cfg_fold)
    all_mods = sorted(modules(sd1) | modules(sd2))
    max_diff = 0.0
    worst_mod = ""
    for mod in all_mods:
        af = folded[mod + A_SUFFIX].float()
        bf = folded[mod + B_SUFFIX].float()
        delta_fold = sf * (bf @ af)
        delta_sum = torch.zeros_like(delta_fold)
        if (mod + A_SUFFIX) in sd1:
            delta_sum = delta_sum + s1 * (sd1[mod + B_SUFFIX].float() @ sd1[mod + A_SUFFIX].float())
        if (mod + A_SUFFIX) in sd2:
            delta_sum = delta_sum + s2 * (sd2[mod + B_SUFFIX].float() @ sd2[mod + A_SUFFIX].float())
        diff = float((delta_fold - delta_sum).abs().max().item())
        if diff > max_diff:
            max_diff = diff
            worst_mod = mod
    passed = max_diff < tol
    receipt = {
        "modules_checked": len(all_mods),
        "r1": int(cfg1["r"]),
        "alpha1": cfg1["lora_alpha"],
        "r2": int(cfg2["r"]),
        "alpha2": cfg2["lora_alpha"],
        "r_folded": int(cfg_fold["r"]),
        "alpha_folded": cfg_fold["lora_alpha"],
        "max_abs_diff_fp32": max_diff,
        "worst_module": worst_mod,
        "tolerance": tol,
        "passed": passed,
    }
    if not passed:
        raise AssertionError(f"Dense-delta parity failed: max_abs_diff={max_diff:.3e} >= {tol:.3e} on {worst_mod}")
    return receipt


def fold_config(cfg1: dict[str, Any], cfg2: dict[str, Any]) -> dict[str, Any]:
    def targets(cfg: dict[str, Any]):
        t = cfg["target_modules"]
        return set(t) if isinstance(t, list) else t

    if targets(cfg1) != targets(cfg2):
        raise ValueError("stages adapt different target_modules")
    r_fold = int(cfg1["r"]) + int(cfg2["r"])
    return {
        **cfg2,
        "r": r_fold,
        "lora_alpha": r_fold,
        "lora_dropout": 0.0,
        "rank_pattern": {},
        "alpha_pattern": {},
        "base_model_name_or_path": cfg1["base_model_name_or_path"],
        "revision": cfg1.get("revision"),
    }


def fold_pair(
    stage1: Path,
    stage2: Path,
    out: Path,
    *,
    verify_parity: bool = False,
    parity_json: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    sd1, cfg1 = load_adapter(stage1)
    sd2, cfg2 = load_adapter(stage2)
    cfg = fold_config(cfg1, cfg2)
    folded = fold_state(sd1, cfg1, sd2, cfg2)
    parity = verify_dense_delta_parity(sd1, cfg1, sd2, cfg2, folded, cfg) if verify_parity else None
    out.mkdir(parents=True, exist_ok=True)
    save_file(folded, str(out / ADAPTER), metadata={"format": "pt"})
    (out / CONFIG).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if parity is not None and parity_json is not None:
        parity_json.parent.mkdir(parents=True, exist_ok=True)
        parity_json.write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    return cfg, parity


def fold_staged(staged: Path, backup: Path) -> None:
    """Back up each pre-fold pair outside staged/, then write the folded adapter in place."""
    for model_dir in sorted(p for p in staged.iterdir() if p.is_dir()):
        saved = backup / model_dir.name
        if (model_dir / "stage1_sft_lora").is_dir():
            saved.mkdir(parents=True, exist_ok=True)
            shutil.move(str(model_dir / "stage1_sft_lora"), str(saved / "stage1_sft_lora"))
            (saved / "stage2_grpo_lora").mkdir(exist_ok=True)
            for name in (ADAPTER, CONFIG):
                shutil.move(str(model_dir / name), str(saved / "stage2_grpo_lora" / name))
        if not (saved / "stage1_sft_lora").is_dir():
            continue
        cfg, _ = fold_pair(saved / "stage1_sft_lora", saved / "stage2_grpo_lora", model_dir)
        print(f"{model_dir.name}: folded r={cfg['r']} alpha={cfg['lora_alpha']}")


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "--stage1":
        ap = argparse.ArgumentParser(description="Fold Stage 1 + Stage 2 LoRA adapters.")
        ap.add_argument("--stage1", type=Path, required=True)
        ap.add_argument("--stage2", type=Path, required=True)
        ap.add_argument("--output", type=Path, required=True)
        ap.add_argument("--verify-parity", action="store_true")
        ap.add_argument("--parity-json", type=Path, default=None)
        args = ap.parse_args(argv[1:])
        if args.verify_parity and args.parity_json is None:
            args.parity_json = args.output / PARITY_RECEIPT
        cfg, parity = fold_pair(
            args.stage1,
            args.stage2,
            args.output,
            verify_parity=args.verify_parity,
            parity_json=args.parity_json,
        )
        msg = f"folded r={cfg['r']} alpha={cfg['lora_alpha']} -> {args.output}"
        if parity is not None:
            msg += f" (parity max_abs_diff={parity['max_abs_diff_fp32']:.3e}, modules={parity['modules_checked']})"
        print(msg, flush=True)
        return 0
    if len(argv) == 5 and argv[1] == "--pair":
        fold_pair(Path(argv[2]), Path(argv[3]), Path(argv[4]))
        return 0
    if len(argv) == 3:
        fold_staged(Path(argv[1]), Path(argv[2]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
