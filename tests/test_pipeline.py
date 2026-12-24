from __future__ import annotations

import json
import random
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.tuner.lora import LoRALinear

from limbic_lab.extract import (
    clean_user_input,
    extract_antigravity_sessions,
    extract_generic_jsonl,
    split_sessions_chronologically,
)
from limbic_lab.judge import parse_judge_json
from limbic_lab.schema import PreferencePair
from limbic_lab.train import (
    LoRAConfig,
    TrainConfig,
    completion_logprob,
    dpo_micro_update,
    lora_disabled,
    sample_replay_batch,
    save_lora_adapter,
)


class _ToyTokenizer:
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [(ord(ch) % 60) + 2 for ch in text]
        return ([0] + ids) if add_special_tokens else ids


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 64, dims: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dims)
        self.proj = LoRALinear(dims, dims, r=4, scale=8.0)
        self.head = nn.Linear(dims, vocab)

    def __call__(self, tokens: mx.array) -> mx.array:
        h = self.embed(tokens)
        h = nn.silu(self.proj(h))
        return self.head(h)


def test_extract_antigravity_and_split(tmp_path: Path) -> None:
    for idx in range(5):
        log = tmp_path / f"sess-{idx}" / ".system_generated" / "logs" / "transcript.jsonl"
        log.parent.mkdir(parents=True)
        events = [
            {
                "type": "USER_INPUT",
                "created_at": f"2026-01-0{idx+1}T00:00:00Z",
                "content": "<USER_REQUEST>\nWhere are my keys?\n</USER_REQUEST>\n<ADDITIONAL_METADATA>x</ADDITIONAL_METADATA>",
            },
            {"type": "PLANNER_RESPONSE", "content": "Check the kitchen counter."},
            {"type": "GENERIC", "exit_code": 0, "content": "kitchen=empty"},
            {
                "type": "USER_INPUT",
                "created_at": f"2026-01-0{idx+1}T00:01:00Z",
                "content": "<USER_REQUEST>\nNot there, found them in my jacket.\n</USER_REQUEST>",
            },
            {"type": "PLANNER_RESPONSE", "content": "Noted."},
        ]
        log.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    sessions = extract_antigravity_sessions(tmp_path, min_user_turns=2)
    assert len(sessions) == 5
    first = sessions[0][0]
    assert first.query == "Where are my keys?"
    assert first.tool_outcomes == ["[exit=0] kitchen=empty"]
    assert first.user_followup == "Not there, found them in my jacket."

    train_eps, eval_eps = split_sessions_chronologically(sessions, eval_fraction=0.2)
    assert len(train_eps) == 8
    assert len(eval_eps) == 2
    assert {e.session_id for e in eval_eps} == {"sess-4"}


def test_extract_generic_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "chats.jsonl"
    row = {
        "session_id": "omb-1",
        "source": "omb",
        "messages": [
            {"role": "user", "content": "Check the deployment"},
            {"role": "tool", "content": "service healthy"},
            {"role": "assistant", "content": "Looks healthy."},
            {"role": "user", "content": "Thanks, check disk too."},
            {"role": "assistant", "content": "40% free."},
        ],
    }
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    sessions = extract_generic_jsonl(p, min_user_turns=2)
    assert len(sessions) == 1
    assert sessions[0][0].source == "omb"
    assert sessions[0][0].user_followup == "Thanks, check disk too."


def test_clean_user_input_fallback() -> None:
    assert clean_user_input("plain text") == "plain text"


def test_parse_judge_json_variants() -> None:
    v1 = parse_judge_json(
        '```json\n{"action": "ranked", "chosen": "check jacket", "rejected": "check kitchen", "reason": "verified"}\n```'
    )
    assert v1.action == "ranked"
    assert v1.chosen == "check jacket"

    v2 = parse_judge_json('{"action": "ranked", "chosen": "same", "rejected": "same"}')
    assert v2.action == "skip"

    v3 = parse_judge_json("not valid json")
    assert v3.action == "skip"


def test_replay_batch_sampling() -> None:
    older = [
        PreferencePair(f"old-{i}", "s", i, "", "p", "c", "r", "ranked")
        for i in range(10)
    ]
    new = [PreferencePair("new-0", "s", 10, "", "p", "c", "r", "grounded_fallback")]
    batch = sample_replay_batch(new, older + new, batch_size=4, replay_ratio=0.75, rng=random.Random(1))
    assert len(batch) == 4
    assert any(p.pair_id == "new-0" for p in batch)
    assert sum(1 for p in batch if p.pair_id.startswith("old-")) == 3


def test_dpo_micro_update_and_lora_toggle(tmp_path: Path) -> None:
    mx.random.seed(0)
    model = _ToyLM()
    model.freeze()
    model.proj.unfreeze(keys=["lora_a", "lora_b"])
    tok = _ToyTokenizer()

    pair = PreferencePair(
        pair_id="p1",
        session_id="s1",
        turn_index=0,
        created_at="",
        prompt="keys?",
        chosen="jacket",
        rejected="kitchen",
        source="grounded_fallback",
    )

    p_ids = tok.encode(pair.prompt)
    c_ids = tok.encode(pair.chosen, add_special_tokens=False) + [tok.eos_token_id]
    r_ids = tok.encode(pair.rejected, add_special_tokens=False) + [tok.eos_token_id]

    ref_before, _ = completion_logprob(model, p_ids, c_ids)
    mx.eval(ref_before)

    opt = optim.AdamW(learning_rate=5e-2)
    cfg = TrainConfig(learning_rate=5e-2, beta=0.5, nll_weight=0.2, steps_per_update=6)
    m1 = dpo_micro_update(model, tok, [pair], opt, cfg)
    m2 = dpo_micro_update(model, tok, [pair], opt, cfg)

    assert m2["margin"] > 0.0
    assert m2["loss"] < m1["loss"]

    with lora_disabled(model):
        ref_after, _ = completion_logprob(model, p_ids, c_ids)
        mx.eval(ref_after)
    assert abs(float(ref_before.item()) - float(ref_after.item())) < 1e-5

    save_lora_adapter(model, tmp_path / "adapter", LoRAConfig(num_layers=1, rank=4, scale=8.0))
    assert (tmp_path / "adapter" / "adapters.safetensors").exists()
    assert (tmp_path / "adapter" / "adapter_config.json").exists()
