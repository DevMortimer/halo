#!/usr/bin/env python3
"""HF Jobs entry (hopper-1.3.0): halo launch grpo/offline on the turn-forked dataset; compact LoRA adapters only."""
import os, subprocess, sys
ROOT = "/bench/moonshot_4b"
env = {**os.environ, "STAGE_DIR": f"{ROOT}/stage", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HALO_IN_CONTAINER": "1"}
sys.exit(subprocess.run([sys.executable, f"{ROOT}/stage/warden_v2_halo/moonshot/pipeline.py", "train",
                         "--dataset", f"{ROOT}/data/offline_grpo_turn_forked.jsonl", "--out-root", f"{ROOT}/train",
                         "--steps", "60", "--lr", "8e-6", "--kl-beta", "0.02", "--save-steps", "30"],
                        env=env, cwd="/tmp").returncode)
