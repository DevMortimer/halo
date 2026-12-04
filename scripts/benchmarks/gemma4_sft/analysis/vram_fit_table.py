#!/usr/bin/env python
"""Predicted peak memory and gradient-checkpointing policy of a full fine-tuning run at every SFT sweep point.

Builds the model without weights, places its parameters as the run does (the experts split over ``--ep`` ranks, the
rest sharded by FSDP2 over ``--world`` ranks, bf16 weights and AdamW moments) and asks the dynamic VRAM guard's own
selection for each point and device. The base column is the same run with neither the guard nor the fused head loss;
``max`` is the largest batch that column fits, as the reference sweep searches it.

Usage: python scripts/benchmarks/gemma4_sft/analysis/vram_fit_table.py <model dir or id> [--ep 2] [--world 2]
           [--devices 79.6,95.6,140.4]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import transformers  # noqa: E402
from accelerate import init_empty_weights  # noqa: E402

from halo.distributed.expert_parallel.parallelize import ep_claimed_blocks  # noqa: E402
from halo.kernels.gemma4_softcap_flce import _FLCE_TARGET_LOGIT_BYTES  # noqa: E402
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING  # noqa: E402
from halo.models.introspection.config_access import text_config  # noqa: E402
from halo.trainers.vram_gc_guard import (  # noqa: E402
    DYNAMIC_GC_VRAM_THRESHOLD,
    UNFUSED_HEAD_BYTES,
    dynamic_gc_checkpointed_count,
    estimate_layer_activation_bytes,
    select_dynamic_gc_policy,
)

GIB = 1024**3
SEQS = (1024, 2048, 4096, 8192, 16384, 32768)
BF16_BYTES = 2
MAX_BATCH = 64


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--ep", type=int, default=2, help="expert_parallel_size")
    parser.add_argument("--world", type=int, default=2, help="ranks FSDP2 shards the other parameters over")
    parser.add_argument("--devices", default="79.6,95.6,140.4", help="device totals in GiB, as mem_get_info reports")
    args = parser.parse_args()

    config = transformers.AutoConfig.from_pretrained(args.model)
    with init_empty_weights():
        model = getattr(transformers, config.architectures[0])(config)
    text_config(model.config)._attn_implementation = SDPA_FLEX_SLIDING
    vocab = text_config(model.config).vocab_size
    layers = len(text_config(model.config).layer_types)

    total = sum(p.numel() for p in model.parameters())
    experts = sum(p.numel() for _path, block in ep_claimed_blocks(model) for p in block.parameters())
    local = experts // args.ep + (total - experts) // args.world
    weights = grads = local * BF16_BYTES
    moments = 2 * weights
    unsharded = (total - experts) * BF16_BYTES if args.world > 1 else 0
    print(
        f"{config.architectures[0]}: {total / 1e9:.2f}B parameters, {experts / 1e9:.2f}B in experts; a rank holds "
        f"{local / 1e9:.2f}B: weights {weights / GIB:.1f} GiB, AdamW moments {moments / GIB:.1f}, gradients "
        f"{grads / GIB:.1f}, FSDP2 copies during a step {unsharded / GIB:.1f}"
    )

    def base_peak(seq: int, batch: int) -> float:
        layer_bytes, _ = estimate_layer_activation_bytes(model, batch, seq, ep_size=args.ep)
        forward = unsharded + batch * seq * vocab * UNFUSED_HEAD_BYTES + sum(layer_bytes)
        return (weights + moments + max(grads, forward)) / GIB

    def head(seq: int, batch: int, device_gib: float) -> tuple[int, float]:
        layer_bytes, layer_input = estimate_layer_activation_bytes(model, batch, seq, ep_size=args.ep)
        policy, predicted = select_dynamic_gc_policy(
            layer_bytes=layer_bytes,
            live_used_bytes=weights + moments,
            pending_opt_bytes=0,
            pending_grad_bytes=grads,
            unsharded_bytes=unsharded,
            layer_input_bytes=layer_input,
            head_bytes=_FLCE_TARGET_LOGIT_BYTES,
            total_bytes=int(device_gib * GIB),
        )
        return dynamic_gc_checkpointed_count(layers, policy), predicted / GIB

    for device_gib in (float(value) for value in args.devices.split(",")):
        print(f"\n{device_gib:.1f} GiB device, guard bar {DYNAMIC_GC_VRAM_THRESHOLD:.0%}")
        print("| seq | batch | base GiB | base | checkpointed layers | head GiB | head |")
        print("|---:|---:|---:|---|---:|---:|---|")
        for seq in SEQS:
            fitting = [batch for batch in range(1, MAX_BATCH + 1) if base_peak(seq, batch) <= device_gib]
            for label, batch in (("1", 1), ("max", max(fitting, default=1))):
                peak = base_peak(seq, batch)
                checkpointed, predicted = head(seq, batch, device_gib)
                shown = f"{label} ({batch})" if label == "max" else label
                print(
                    f"| {seq} | {shown} | {peak:.1f} | {'fits' if peak <= device_gib else 'does not fit'} | "
                    f"{checkpointed} of {layers} | {predicted:.1f} | "
                    f"{'fits' if predicted <= device_gib else 'does not fit'} |"
                )


if __name__ == "__main__":
    main()
