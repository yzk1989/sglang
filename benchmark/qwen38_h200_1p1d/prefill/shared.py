"""Shared expert epilogue for long prefill batches."""

import torch
from shared_epilogue import apply


def install():
    import sglang.srt.models.qwen2_moe as mod
    from sglang.srt.layers.moe.mega_moe import run_mega_routed_experts

    cls = mod.Qwen2MoeSparseMoeBlock
    old = cls._forward_mega_moe

    def eligible(self, x):
        return (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and len(x) >= 2048
            and self.shared_expert is not None
            and self.shared_expert_gate is not None
            and not self._mega_shared_overlap
        )

    def candidate(self, x, batch):
        if not eligible(self, x):
            return old(self, x, batch)
        router_logits, _ = self.gate(x)
        raw = self._forward_shared_experts(x, apply_gate=False)
        gate = torch.sigmoid(self.shared_expert_gate(x))
        topk = self.topk(x, router_logits)
        if self.enable_shared_expert_fusion:
            topk = self._append_shared_to_topk_output(topk, x)
        assert mod.TopKOutputChecker.format_is_standard(topk)
        out = run_mega_routed_experts(
            self.experts,
            x,
            topk.topk_ids,
            topk.topk_weights,
            hidden_size=self._mega_hidden_size,
            intermediate_size=self._mega_intermediate_size,
            top_k=self._mega_top_k,
            num_tokens=len(x),
        )
        return apply(raw, gate, out)

    cls._forward_mega_moe = candidate
