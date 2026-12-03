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
    fold_two_stage_lora.py STAGED_DIR BACKUP_DIR        # fold every model dir holding stage1_sft_lora/
    fold_two_stage_lora.py --pair STAGE1 STAGE2 OUT     # fold one pair of adapter dirs
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ADAPTER = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"


def load_adapter(adapter_dir: Path) -> tuple[dict[str, torch.Tensor], dict]:
    cfg = json.loads((adapter_dir / CONFIG).read_text(encoding="utf-8"))
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("lora_bias"):
        raise ValueError(f"{adapter_dir}: dora, rslora and lora_bias adapters are not foldable")
    with safe_open(str(adapter_dir / ADAPTER), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, cfg


def scaling(cfg: dict) -> float:
    return cfg["lora_alpha"] / cfg["r"]


def modules(sd: dict[str, torch.Tensor]) -> set[str]:
    bad = [k for k in sd if not k.endswith((A_SUFFIX, B_SUFFIX))]
    if bad:
        raise ValueError(f"unexpected non-LoRA tensors: {bad[:3]}")
    return {k.removesuffix(A_SUFFIX).removesuffix(B_SUFFIX) for k in sd}


def fold_state(
    sd1: dict[str, torch.Tensor], cfg1: dict, sd2: dict[str, torch.Tensor], cfg2: dict
) -> dict[str, torch.Tensor]:
    r1, r2 = cfg1["r"], cfg2["r"]
    s1, s2 = scaling(cfg1), scaling(cfg2)
    out: dict[str, torch.Tensor] = {}
    for mod in sorted(modules(sd1) | modules(sd2)):
        a1, b1 = sd1.get(mod + A_SUFFIX), sd1.get(mod + B_SUFFIX)
        a2, b2 = sd2.get(mod + A_SUFFIX), sd2.get(mod + B_SUFFIX)
        ref_a, ref_b = (a1, b1) if a1 is not None else (a2, b2)
        dtype = ref_a.dtype
        if a1 is None:
            a1, b1 = ref_a.new_zeros((r1, ref_a.shape[1])), ref_b.new_zeros((ref_b.shape[0], r1))
        if a2 is None:
            a2, b2 = ref_a.new_zeros((r2, ref_a.shape[1])), ref_b.new_zeros((ref_b.shape[0], r2))
        # Scale in fp32 and round once: exact when s is a power of two (2.0 here).
        out[mod + A_SUFFIX] = torch.cat([a1, a2], dim=0).contiguous()
        out[mod + B_SUFFIX] = torch.cat([b1.float() * s1, b2.float() * s2], dim=1).to(dtype).contiguous()
    return out


def fold_config(cfg1: dict, cfg2: dict) -> dict:
    def targets(cfg: dict):
        t = cfg["target_modules"]
        return set(t) if isinstance(t, list) else t

    if targets(cfg1) != targets(cfg2):
        raise ValueError("stages adapt different target_modules")
    r_fold = cfg1["r"] + cfg2["r"]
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


def fold_pair(stage1: Path, stage2: Path, out: Path) -> dict:
    sd1, cfg1 = load_adapter(stage1)
    sd2, cfg2 = load_adapter(stage2)
    cfg = fold_config(cfg1, cfg2)
    folded = fold_state(sd1, cfg1, sd2, cfg2)
    out.mkdir(parents=True, exist_ok=True)
    save_file(folded, str(out / ADAPTER), metadata={"format": "pt"})
    (out / CONFIG).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def fold_staged(staged: Path, backup: Path) -> None:
    """Back up each pre-fold pair outside staged/, then write the folded adapter in place.

    Re-running reads the backup, so it is idempotent.
    """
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
        cfg = fold_pair(saved / "stage1_sft_lora", saved / "stage2_grpo_lora", model_dir)
        print(f"{model_dir.name}: folded r={cfg['r']} alpha={cfg['lora_alpha']}")


def main(argv: list[str]) -> int:
    if len(argv) == 5 and argv[1] == "--pair":
        fold_pair(Path(argv[2]), Path(argv[3]), Path(argv[4]))
    elif len(argv) == 3:
        fold_staged(Path(argv[1]), Path(argv[2]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
