"""EP layer for Mistral4 MoE: group-limited routing with a softmax score, linear router fast path, and
CUDA-stream shared-expert overlap."""

from __future__ import annotations

import torch

from halo.distributed.expert_parallel.moe_layer.layer import _shared_overlap_streams
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import mistral4_shared_overlap_enabled
from halo.models.moe.family_specs import MISTRAL4


def _mistral4_shared_overlap_enabled() -> bool:
    return mistral4_shared_overlap_enabled()


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """Overlap the shared-expert MLP on a per-device side stream with routing and routed EP dispatch/compute/combine."""
        if (
            _mistral4_shared_overlap_enabled()
            and hidden_states.is_cuda
            and getattr(self, self._shared_expert_attr, None) is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            orig_shape = hidden_states.shape
            flat = hidden_states.view(-1, orig_shape[-1])
            idx = flat.device.index if flat.device.index is not None else torch.cuda.current_device()
            side = _shared_overlap_streams.get(idx)
            if side is None:
                side = torch.cuda.Stream(device=idx)
                _shared_overlap_streams[idx] = side
            current = torch.cuda.current_stream(idx)
            side.wait_stream(current)
            hidden_states.record_stream(side)
            with torch.cuda.stream(side):
                shared = self._shared_expert_output(hidden_states)
            topk_indices, topk_weights = self._route_hidden_states(flat, **kwargs)
            routed = self._dispatch_compute_combine(
                flat, topk_indices.long(), topk_weights.float(), hidden_states.dtype
            ).view(*orig_shape)
            current.wait_stream(side)
            shared.record_stream(current)
            return routed + shared
        return super().forward(hidden_states, **kwargs)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """Compute bare router logits directly unless hooks or a wrapper require ``Mistral4TopkRouter.forward``'s
        discarded softmax + group-topk passes."""
        gate = self.gate
        if (
            type(gate).__name__ == "Mistral4TopkRouter"
            and not gate._forward_hooks
            and not gate._forward_pre_hooks
            and not gate._backward_hooks
            and not gate._backward_pre_hooks
        ):
            return self._linear_router_logits(flat)
        return super()._router_logits(flat)

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)
