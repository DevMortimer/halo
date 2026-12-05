"""Offline GRPO rows that share a prompt pack it once: loss, log-probs, gradients and MoE routing match the rows scored
each with its own copy of the prompt, under activation checkpointing and LoRA too."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRMSNorm

from halo.models.attention import packed_sdpa
from halo.trainers.grpo.logprob_scoring import dense_row_spans
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_shared_prompt_rows, shared_prompt_groups

# (prompt, completion length). Group "a" has an empty completion row, which scores alone; "c" shares with no one.
ROWS = (("a", 4), ("b", 3), ("a", 6), ("c", 4), ("a", 1), ("b", 5), ("a", 0))
PROMPT_LENGTHS = {"a": 5, "b": 3, "c": 2}
WIDTH = 6
FLAG = "HALO_GRPO_SHARED_PREFIX_KV"


def _config_kwargs():
    return {
        "vocab_size": 64,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "tie_word_embeddings": True,
    }


def _build_model(kind: str):
    torch.manual_seed(0)
    if kind == "moe":
        config = Qwen3MoeConfig(
            **_config_kwargs(),
            intermediate_size=32,
            moe_intermediate_size=16,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
        )
        config._experts_implementation = "eager"  # grouped_mm has no float64 kernel
        return Qwen3MoeForCausalLM(config).double()
    return Qwen3ForCausalLM(Qwen3Config(**_config_kwargs(), intermediate_size=32)).double()


def _norm_in_input_dtype(self, hidden_states):
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))


@pytest.fixture(autouse=True)
def fp64_norms(monkeypatch):
    """The stock norms upcast to float32, which turns two kernels' 1e-16 rounding differences into float32 steps."""
    for norm in (Qwen3RMSNorm, Qwen3MoeRMSNorm):
        monkeypatch.setattr(norm, "forward", _norm_in_input_dtype)


@pytest.fixture(params=["dense", "moe", "lora"])
def model(request, monkeypatch):
    monkeypatch.setattr(
        packed_sdpa, "_PER_DOCUMENT_SDPA_MODEL_TYPES", packed_sdpa._PER_DOCUMENT_SDPA_MODEL_TYPES | {"qwen3_moe"}
    )
    model = _build_model("moe" if request.param == "moe" else "dense")
    if request.param == "lora":
        # Random B so the adapter's gradient reaches every layer, as it does once training has moved it.
        model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj", "v_proj", "down_proj"]))
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(parameter, std=0.1)
    return model.train()


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (2**40, 2**40))
    return object.__new__(OfflineGRPOTrainer)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    prompts = {key: torch.randint(1, 64, (length,), generator=generator) for key, length in PROMPT_LENGTHS.items()}
    prompt_width = max(PROMPT_LENGTHS.values())
    input_ids = torch.zeros(len(ROWS), prompt_width + WIDTH, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, (key, completion) in enumerate(ROWS):
        prompt = prompts[key]
        real = slice(prompt_width - len(prompt), prompt_width + completion)
        input_ids[row, real] = torch.cat([prompt, torch.randint(1, 64, (completion,), generator=generator)])
        attention_mask[row, real] = 1
    return input_ids, attention_mask


def _loss_and_grads(trainer, model, input_ids, attention_mask, checkpointed: bool):
    """A fixed random weight per scored token, so every position's gradient reaches the parameters."""
    if checkpointed:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    model.zero_grad()
    logps = trainer._fast_packed_logps_impl(model, input_ids, attention_mask, WIDTH)
    weights = torch.randn(logps.shape, generator=torch.Generator().manual_seed(2), dtype=logps.dtype)
    scored = attention_mask[:, -WIDTH:].bool()
    loss = (logps * weights)[scored].sum()
    loss.backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return logps.detach(), loss.detach(), grads


def _recorded_query_tokens(monkeypatch) -> list[int]:
    """Query elements per call: a one-token query is regrouped by key-value head, which keeps its element count."""
    calls = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def recording(query, key, value, attn_mask=None, **kwargs):
        calls.append(query.numel())
        return sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording)
    return calls


@pytest.mark.cpu
@pytest.mark.parametrize("checkpointed", [False, True])
def test_shared_prompt_rows_match_replicated_prompts(model, trainer, monkeypatch, checkpointed):
    input_ids, attention_mask = _batch()
    queries = _recorded_query_tokens(monkeypatch)
    monkeypatch.setenv(FLAG, "0")
    replicated = _loss_and_grads(trainer, model, input_ids, attention_mask, checkpointed)
    replicated_tokens, queries[:] = sum(queries), []
    monkeypatch.setenv(FLAG, "1")
    shared = _loss_and_grads(trainer, model, input_ids, attention_mask, checkpointed)

    # Group "a" (3 scored rows, prompt 5) and "b" (2 rows, prompt 3) pack their prompt once.
    passes = model.config.num_hidden_layers * (2 if checkpointed else 1)
    per_token = model.config.num_attention_heads * model.config.head_dim
    assert sum(queries) == replicated_tokens - passes * (2 * 5 + 1 * 3) * per_token
    (logps, loss, grads), (replicated_logps, replicated_loss, replicated_grads) = shared, replicated
    scored = attention_mask[:, -WIDTH:].bool()
    torch.testing.assert_close(logps[scored], replicated_logps[scored], rtol=0, atol=1e-10)
    assert abs(loss - replicated_loss) < 1e-10
    cosine = torch.dot(grads, replicated_grads) / (grads.norm() * replicated_grads.norm())
    assert cosine > 1 - 1e-12
    # The MoE router's softmax stays float32, which lifts the same 1e-16 differences to about 1e-10.
    atol = 1e-9 if isinstance(model, Qwen3MoeForCausalLM) else 1e-11
    torch.testing.assert_close(grads, replicated_grads, rtol=0, atol=atol)


@pytest.mark.cpu
def test_prepared_groups_are_found_on_the_host_batch_and_follow_the_flag(trainer, monkeypatch):
    input_ids, attention_mask = _batch()
    width = max(PROMPT_LENGTHS.values())
    batch = {
        "prompt_input_ids": input_ids[:, :width],
        "prompt_attention_mask": attention_mask[:, :width],
        "completion_attention_mask": attention_mask[:, width:],
    }
    trainer._prepare_row_tables(batch)
    assert trainer._prepared_prompt_groups[1] == [[0, 2, 4], [1, 5]]
    monkeypatch.setenv(FLAG, "0")
    trainer._prepare_row_tables(batch)
    assert trainer._prepared_prompt_groups[1] == []


@pytest.mark.cpu
def test_shared_prompt_rows_route_every_token_to_the_same_experts(trainer, monkeypatch):
    monkeypatch.setattr(
        packed_sdpa, "_PER_DOCUMENT_SDPA_MODEL_TYPES", packed_sdpa._PER_DOCUMENT_SDPA_MODEL_TYPES | {"qwen3_moe"}
    )
    model = _build_model("moe").train()
    model.gradient_checkpointing_enable({"use_reentrant": False})
    input_ids, attention_mask = _batch()
    spans, n_comps = dense_row_spans(attention_mask, WIDTH)
    groups = shared_prompt_groups(input_ids[:, :-WIDTH], spans, n_comps)
    assert groups == [[0, 2, 4], [1, 5]]

    chosen = []
    for layer in model.model.layers:
        layer.mlp.gate.register_forward_hook(lambda module, args, output: chosen.append(output[2].clone()))

    def routed(share: bool) -> list[torch.Tensor]:
        chosen.clear()
        monkeypatch.setenv(FLAG, "1" if share else "0")
        trainer._fast_packed_logps_impl(model, input_ids, attention_mask, WIDTH).sum().backward()
        # The checkpointed backward routes every layer again; it must pick the forward's experts.
        forward, recompute = chosen[: len(model.model.layers)], chosen[len(model.model.layers) :]
        assert all(torch.equal(a, b) for a, b in zip(forward, reversed(recompute), strict=True))
        return forward

    replicated = routed(False)
    shared = routed(True)

    # Each row's tokens, row after row, in either layout: a group's rows read its prompt document then their own.
    rows = build_shared_prompt_rows(input_ids, spans, [max(n, 1) for n in n_comps], groups, input_ids.size(1) - WIDTH)
    edges = rows.kwargs["cu_seq_lens_q"].tolist()
    documents = [range(lo, hi) for lo, hi in zip(edges, edges[1:], strict=False)]
    layout, cursor, grouped = {}, 0, {row for members in groups for row in members}
    for row in range(len(ROWS)):
        if row not in grouped:
            layout[row], cursor = list(documents[cursor]), cursor + 1
        elif row == next(members[0] for members in groups if row in members):
            members = next(m for m in groups if m[0] == row)
            for offset, member in enumerate(members, start=1):
                layout[member] = list(documents[cursor]) + list(documents[cursor + offset])
            cursor += 1 + len(members)
    flats, offset = {}, 0
    for row, (lo, hi) in enumerate(spans):
        flats[row] = list(range(offset, offset + hi - lo))
        offset += hi - lo
    for layer in range(len(replicated)):
        for row in range(len(ROWS)):
            assert torch.equal(shared[layer][layout[row]], replicated[layer][flats[row]])
