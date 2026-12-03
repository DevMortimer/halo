#!/usr/bin/env python3
"""End-to-end 3-seed real `vllm serve` (`run_vllm_and_eval.sh`) + honest 200-item GSM8K evaluator.

Runs inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0`:
  For each track:
    1. Base model evaluation:
       - Starts real `vllm serve <BASE_MODEL>` and runs `run_vllm_and_eval.sh` with
         `VLLM_SERVER_URL=http://127.0.0.1:8000` (proving external VLLM_SERVER_URL passthrough!)
         across 3 seeds (`42,137,2026`) on all 127 held-out tasks.
       - Runs honest 200-item `eval_gsm8k_retention.py --backend vllm` on the same live server.
    2. Merges Halo-trained LoRA adapter(s) (`stage1_sft_lora` + `stage2_grpo_lora`) into full BF16
       on local NVMe `/tmp/merged_<track>`.
    3. Halo-Trained model evaluation:
       - Runs SELF-CONTAINED `bash warden_v2_halo/eval/run_vllm_and_eval.sh --model /tmp/merged_<track> ...`
         (with `VLLM_SERVER_URL` unset, proving the exact self-contained judge rerun command end-to-end!)
         across 3 seeds (`42,137,2026`) on all 127 held-out tasks.
       - Starts `vllm serve /tmp/merged_<track>` once for honest 200-item GSM8K retention comparison.
    4. Emits `<track>_ab_vllm_3seed.json` via `eval_warden_v2.py --compare-json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

EVAL_SPECS: dict[str, dict[str, Any]] = {
    "ft-hf": {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": None,
        "is_vlm": False,
        "tool_call_parser": "hermes",
        "extra_vllm_args": ["--max-model-len", "12288", "--gpu-memory-utilization", "0.85"],
        "gsm8k_preserve_special": False,
    },
    "ft-mistral": {
        "base_model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "revision": None,
        "is_vlm": True,
        "tool_call_parser": "mistral",
        "extra_vllm_args": ["--max-model-len", "12288", "--gpu-memory-utilization", "0.85"],
        "gsm8k_preserve_special": False,
    },
    "ft-meta": {
        "base_model": "meta-models/Muse-Glimmer-30B",
        "revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
        "is_vlm": True,
        "tool_call_parser": "muse_glimmer",
        "extra_vllm_args": [
            "--reasoning-parser",
            "muse_glimmer",
            "--chat-template",
            "/tmp/halo_jinja/muse-glimmer-reasoning-effort.jinja",
            "--max-model-len",
            "12288",
            "--gpu-memory-utilization",
            "0.88",
        ],
        "gsm8k_preserve_special": False,
    },
    "ft-nemotron": {
        "base_model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "revision": None,
        "is_vlm": False,
        "tool_call_parser": "qwen3_coder",
        "extra_vllm_args": [
            "--trust-remote-code",
            "--mamba-ssm-cache-dtype",
            "float32",
            "--reasoning-parser",
            "nemotron_v3",
            "--max-model-len",
            "12288",
            "--gpu-memory-utilization",
            "0.88",
        ],
        "gsm8k_preserve_special": False,
    },
}


def _ensure_deps(pkg_dir: Path) -> None:
    missing = []
    for mod, pip_name in [("pytest", "pytest"), ("datasets", "datasets"), ("peft", "peft")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pip_name)
    if missing:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", *missing]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        print(f"[vllm-eval] Installed deps: {missing}", flush=True)

    # Extract Muse-Glimmer jinja template from db5cca3f archive for vLLM serving.
    jinja_dir = Path("/tmp/halo_jinja")
    jinja_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "tar",
            "-xzf",
            str(pkg_dir / "halo-db5cca3f.tar.gz"),
            "-C",
            str(jinja_dir),
            "--strip-components=2",
            "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        ],
        check=True,
    )


def _wait_health(port: int, proc: subprocess.Popen[Any], log_path: Path, timeout: int = 300) -> None:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-50:]
            raise RuntimeError(f"vllm serve exited rc={proc.returncode}:\n" + "\n".join(tail))
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    print(f"[vllm-eval] vllm serve healthy in {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"vllm serve did not become healthy within {timeout}s")


def _stop_server(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=10)
    time.sleep(2.0)


def _start_vllm(
    model_path: str,
    *,
    port: int,
    tool_call_parser: str,
    extra_args: list[str],
    revision: str | None,
    log_path: Path,
) -> subprocess.Popen[Any]:
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        tool_call_parser,
        *extra_args,
    ]
    if revision:
        cmd += ["--revision", revision]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[vllm-eval] Starting: {' '.join(cmd)}", flush=True)
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    _wait_health(port, proc, log_path, timeout=360)
    return proc


def merge_halo_adapters_to_nvme(
    *,
    base_model: str,
    revision: str | None,
    is_vlm: bool,
    ckpt_dir: Path,
    merged_dir: Path,
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "cpu",
        "trust_remote_code": True,
    }
    if revision:
        load_kwargs["revision"] = revision

    model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    print(f"[merge] Loading {base_model} ({model_cls.__name__}) in BF16 on CPU...", flush=True)
    model = model_cls.from_pretrained(base_model, **load_kwargs)

    stage1 = ckpt_dir / "stage1_sft_lora"
    stage2 = ckpt_dir / "stage2_grpo_lora"
    for label, adir in [("stage1_sft_lora", stage1), ("stage2_grpo_lora", stage2)]:
        if (adir / "adapter_model.safetensors").exists():
            print(f"[merge] Applying and merging {label} from {adir}...", flush=True)
            try:
                model = PeftModel.from_pretrained(model, str(adir))
                model = model.merge_and_unload()
            except ValueError as exc:
                if "incompatible with Mamba-based models" not in str(exc):
                    raise
                from safetensors.torch import load_file as _load_sf

                cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
                scale = float(cfg["lora_alpha"]) / float(cfg["r"])
                sd = _load_sf(str(adir / "adapter_model.safetensors"), device="cpu")
                pairs: dict[str, dict[str, Any]] = {}
                for k, v in sd.items():
                    clean = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
                    if ".lora_A." in clean:
                        mod = clean.split(".lora_A.", 1)[0]
                        pairs.setdefault(mod, {})["A"] = v
                    elif ".lora_B." in clean:
                        mod = clean.split(".lora_B.", 1)[0]
                        pairs.setdefault(mod, {})["B"] = v
                params = dict(model.named_parameters())
                folded = 0
                with torch.no_grad():
                    for mod, ab in pairs.items():
                        pname = f"{mod}.weight"
                        assert pname in params, f"Missing base param {pname} for LoRA module {mod}"
                        p = params[pname]
                        delta = (ab["B"].float() @ ab["A"].float()) * scale
                        p.data.add_(delta.to(dtype=p.dtype))
                        folded += 1
                assert folded == len(pairs) and folded > 0, f"LoRA fold mismatch: {folded} vs {len(pairs)}"
                print(f"[merge] Direct exact LoRA fold applied {folded} modules (scale={scale}) for Mamba model", flush=True)

    print(f"[merge] Saving full merged BF16 checkpoint to {merged_dir}...", flush=True)
    model.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
    del model
    gc.collect()

    tok_kwargs = {"trust_remote_code": True}
    if revision:
        tok_kwargs["revision"] = revision
    if is_vlm:
        try:
            proc = AutoProcessor.from_pretrained(base_model, **tok_kwargs)
            proc.save_pretrained(str(merged_dir))
        except Exception:
            tok = AutoTokenizer.from_pretrained(base_model, **tok_kwargs)
            tok.save_pretrained(str(merged_dir))
    else:
        tok = AutoTokenizer.from_pretrained(base_model, **tok_kwargs)
        tok.save_pretrained(str(merged_dir))

    print(f"[merge] Merged BF16 ready at {merged_dir} in {time.time() - t0:.1f}s", flush=True)


def eval_track(track: str, warden_dir: Path, out_root: Path, workers: int, gsm8k_items: int, seeds: str) -> None:
    spec = EVAL_SPECS[track]
    res_dir = out_root / "results"
    logs_dir = out_root / "logs"
    res_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    base_swe_json = res_dir / f"{track}_base_vllm_3seed.json"
    base_gsm_json = res_dir / f"{track}_base_gsm8k_200.json"
    trained_swe_json = res_dir / f"{track}_trained_vllm_3seed.json"
    trained_gsm_json = res_dir / f"{track}_trained_gsm8k_200.json"
    ab_json = res_dir / f"{track}_ab_vllm_3seed.json"

    runner = warden_dir / "eval" / "run_vllm_and_eval.sh"
    gsm_script = warden_dir / "eval" / "eval_gsm8k_retention.py"
    eval_script = warden_dir / "eval" / "eval_warden_v2.py"

    # 1. Base model via external VLLM_SERVER_URL (proves VLLM_SERVER_URL passthrough + avoids double load).
    if not (base_swe_json.exists() and base_gsm_json.exists()):
        srv = _start_vllm(
            spec["base_model"],
            port=8000,
            tool_call_parser=spec["tool_call_parser"],
            extra_args=list(spec["extra_vllm_args"]),
            revision=spec["revision"],
            log_path=logs_dir / f"{track}_base_vllm.log",
        )
        try:
            env_ext = os.environ.copy()
            env_ext["VLLM_SERVER_URL"] = "http://127.0.0.1:8000"
            if not base_swe_json.exists():
                subprocess.run(
                    [
                        "bash",
                        str(runner),
                        "--model",
                        spec["base_model"],
                        "--seeds",
                        seeds,
                        "--workers",
                        str(workers),
                        "--output-json",
                        str(base_swe_json),
                    ],
                    env=env_ext,
                    check=True,
                )
            if not base_gsm_json.exists():
                gsm_cmd = [
                    sys.executable,
                    str(gsm_script),
                    "--backend",
                    "vllm",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    spec["base_model"],
                    "--n-items",
                    str(gsm8k_items),
                    "--max-tokens",
                    "1536",
                    "--workers",
                    "32",
                    "--label",
                    f"{track}_base",
                    "--output-json",
                    str(base_gsm_json),
                ]
                if spec["gsm8k_preserve_special"]:
                    gsm_cmd.append("--preserve-special-tokens")
                subprocess.run(gsm_cmd, check=True)
        finally:
            _stop_server(srv)

    # 2. Stage merged BF16 checkpoint on fast local NVMe (preferring Halo streaming-merged BF16 from training).
    ckpt_dir = out_root / "checkpoints" / track
    merged_src = ckpt_dir / "merged_bf16"
    merged_dir = Path(f"/tmp/merged_{track}")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    if (merged_src / "config.json").exists():
        t_cp = time.time()
        print(f"[vllm-eval] Staging pre-merged BF16 from {merged_src} to {merged_dir}...", flush=True)
        shutil.copytree(merged_src, merged_dir)
        print(f"[vllm-eval] Staged merged BF16 in {time.time() - t_cp:.1f}s", flush=True)
    else:
        assert (ckpt_dir / "stage2_grpo_lora" / "adapter_model.safetensors").exists(), f"Missing Halo checkpoint for {track}"
        merge_halo_adapters_to_nvme(
            base_model=spec["base_model"],
            revision=spec["revision"],
            is_vlm=bool(spec["is_vlm"]),
            ckpt_dir=ckpt_dir,
            merged_dir=merged_dir,
        )

    try:
        # 3A. Halo-Trained 3-seed SWE via SELF-CONTAINED run_vllm_and_eval.sh (VLLM_SERVER_URL UNSET!).
        if not trained_swe_json.exists():
            env_self = os.environ.copy()
            env_self.pop("VLLM_SERVER_URL", None)
            subprocess.run(
                [
                    "bash",
                    str(runner),
                    "--model",
                    str(merged_dir),
                    "--tool-call-parser",
                    spec["tool_call_parser"],
                    "--health-timeout",
                    "360",
                    "--seeds",
                    seeds,
                    "--workers",
                    str(workers),
                    "--vllm-log",
                    str(logs_dir / f"{track}_trained_vllm_selfcontained.log"),
                    "--output-json",
                    str(trained_swe_json),
                    "--",
                    *spec["extra_vllm_args"],
                ],
                env=env_self,
                check=True,
            )

        # 3B. Halo-Trained honest 200-item GSM8K via real vllm serve.
        if not trained_gsm_json.exists():
            srv_t = _start_vllm(
                str(merged_dir),
                port=8000,
                tool_call_parser=spec["tool_call_parser"],
                extra_args=list(spec["extra_vllm_args"]),
                revision=None,
                log_path=logs_dir / f"{track}_trained_gsm8k_vllm.log",
            )
            try:
                gsm_t_cmd = [
                    sys.executable,
                    str(gsm_script),
                    "--backend",
                    "vllm",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    str(merged_dir),
                    "--n-items",
                    str(gsm8k_items),
                    "--max-tokens",
                    "1536",
                    "--workers",
                    "32",
                    "--label",
                    f"{track}_halo_trained",
                    "--compare-baseline-json",
                    str(base_gsm_json),
                    "--output-json",
                    str(trained_gsm_json),
                ]
                if spec["gsm8k_preserve_special"]:
                    gsm_t_cmd.append("--preserve-special-tokens")
                subprocess.run(gsm_t_cmd, check=True)
            finally:
                _stop_server(srv_t)

        # 4. Emit A/B comparison JSON.
        if not ab_json.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    "--compare-json",
                    str(base_swe_json),
                    str(trained_swe_json),
                    "--output-json",
                    str(ab_json),
                ],
                check=True,
            )
    finally:
        shutil.rmtree(merged_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkg-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--tracks", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--gsm8k-items", type=int, default=200)
    parser.add_argument("--seeds", default="42,137,2026")
    args = parser.parse_args()

    t0 = time.time()
    _ensure_deps(args.pkg_dir)
    local_warden = Path("/tmp/warden_v2_halo")
    if local_warden.exists():
        shutil.rmtree(local_warden)
    shutil.copytree(args.pkg_dir / "warden_v2_halo", local_warden)

    for track in [t.strip() for t in args.tracks.split(",") if t.strip()]:
        eval_track(track, local_warden, args.out_root, args.workers, args.gsm8k_items, args.seeds)

    wall = round(time.time() - t0, 1)
    print(f"[vllm-eval] ALL TRACKS DONE in {wall}s (~${wall * 5.0 / 3600.0:.2f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
