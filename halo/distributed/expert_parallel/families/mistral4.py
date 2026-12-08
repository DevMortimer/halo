"""EP layer for Mistral4 MoE: direct router projection and fused softmax-top-k routing on CUDA."""

from __future__ import annotations

import torch

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import mistral4_fused_router_enabled
from halo.kernels.mistral4_fused import can_fuse_softmax_topk, fused_softmax_topk_routing
from halo.models.moe.family_specs import MISTRAL4


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """Compute bare router logits directly unless hooks require ``Mistral4TopkRouter.forward``."""
        gate = self.gate
        if type(gate).__name__ == "Mistral4TopkRouter" and not (
            gate._forward_hooks or gate._forward_pre_hooks or gate._backward_hooks or gate._backward_pre_hooks
        ):
            return self._linear_router_logits(flat)
        return super()._router_logits(flat)

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run single-launch fused softmax-top-k when ``n_group == 1`` and no replay override is armed."""
        if (
            self.n_group == 1
            and self._forced_topk_indices is None
            and mistral4_fused_router_enabled()
            and can_fuse_softmax_topk(router_logits, self.top_k)
        ):
            target = self._native_balancing_target()
            native_bias = getattr(*target) if target is not None else None
            transient_bias = self._transient_balancing_bias(router_logits)
            bias = (
                native_bias + transient_bias
                if native_bias is not None and transient_bias is not None
                else (transient_bias if transient_bias is not None else native_bias)
            )
            return fused_softmax_topk_routing(
                router_logits, bias, top_k=self.top_k, norm_topk_prob=self.norm_topk_prob,
                routed_scaling_factor=self.routed_scaling_factor, eps=self._TOPK_WEIGHT_NORM_EPS,
            )  # fmt: skip
        return super().route_tokens_to_experts(router_logits)
