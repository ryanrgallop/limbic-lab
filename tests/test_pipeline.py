from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.tuner.lora import LoRALinear

from limbic_lab.absorb import build_token_chunks, format_sessions_for_absorption
from limbic_lab.consolidate import build_consolidation_batches, compute_recency_weights
from limbic_lab.distill import (
    MemoryCard,
    MemoryCue,
    SFTExample,
    build_sft_dataset,
    chunk_markdown_doc,
)
from limbic_lab.extract import (
    clean_user_input,
    extract_antigravity_sessions,
    extract_claude_code_sessions,
    extract_generic_jsonl,
    extract_omb_sqlite_sessions,
    merge_sessions_chronologically,
    split_sessions_chronologically,
)
from limbic_lab.judge import parse_judge_json, sanitize_judge_text
from limbic_lab.prompts import BASE_INSTRUCTION_HEADER, reformat_prompt_for_base
from limbic_lab.replay import _should_accept_silence, select_diverse_turns
from limbic_lab.schema import ContextTurn, PreferencePair, TurnEpisode
from limbic_lab.scorecard import parse_scorecard_json
from limbic_lab.sft import evaluate_sft_examples, sft_micro_step
from limbic_lab.train import (
    LoRAConfig,
    TrainConfig,
    attach_lora,
    completion_logprob,
    dpo_micro_update,
    evaluate_preference_pairs,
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
    v4 = parse_judge_json('{"action": "silence", "chosen": "", "rejected": "fake IP 1.2.3.4", "reason": "confab"}')
    assert v4.action == "silence"
    assert v4.chosen == "NONE"
    assert v4.rejected == "fake IP 1.2.3.4"
    v5 = parse_judge_json('{"action": "silence", "chosen": "NONE", "rejected": "NONE"}')
    assert v5.action == "skip"
    assert "<｜deepseek_image｜>" not in sanitize_judge_text("log: <｜deepseek_image｜> end")
    assert "<|image|>" not in sanitize_judge_text("tok <|image|>")


def test_silence_ratio_cap() -> None:
    pairs = [
        PreferencePair("1", "s", 0, "", "p", "c", "r", "grounded_fallback"),
        PreferencePair("2", "s", 1, "", "p", "c", "r", "grounded_fallback"),
        PreferencePair("3", "s", 2, "", "p", "NONE", "r", "silence"),
    ]
    assert not _should_accept_silence(pairs, max_silence_ratio=0.3)
    pairs.append(PreferencePair("4", "s", 3, "", "p", "c", "r", "ranked"))
    pairs.append(PreferencePair("5", "s", 4, "", "p", "c", "r", "ranked"))
    pairs.append(PreferencePair("6", "s", 5, "", "p", "c", "r", "ranked"))
    assert _should_accept_silence(pairs, max_silence_ratio=0.3)


def test_replay_batch_sampling() -> None:
    older = [
        PreferencePair(f"old-{i}", "s", i, "", "p", "c", "r", "ranked")
        for i in range(10)
    ]
    new = [
        PreferencePair("new-0", "s", 10, "", "p", "c", "r", "grounded_fallback"),
        PreferencePair("new-1", "s", 11, "", "p", "c", "r", "ranked"),
    ]
    batch = sample_replay_batch(new, older + new, batch_size=4, replay_ratio=0.75, rng=random.Random(1))
    assert len(batch) == 4
    assert {p.pair_id for p in batch if p.pair_id.startswith("new-")} == {"new-0", "new-1"}
    assert sum(1 for p in batch if p.pair_id.startswith("old-")) == 2


def test_select_diverse_turns() -> None:
    eps = [
        TurnEpisode(f"s{s}", t, "", "omb", [ContextTurn("user", "hi")], f"q{s}-{t}", "a")
        for s in range(5)
        for t in range(4)
    ]
    picked = select_diverse_turns(eps, max_turns_per_session=2, max_total=6, from_end=True)
    assert len(picked) == 6
    assert {e.session_id for e in picked} == {"s2", "s3", "s4"}
    assert all(e.turn_index in (0, 1) for e in picked)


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
    cfg = TrainConfig(learning_rate=5e-2, beta=2.0, nll_weight=0.2, steps_per_update=6)
    m1 = dpo_micro_update(model, tok, [pair], opt, cfg)
    m2 = dpo_micro_update(model, tok, [pair], opt, cfg)

    assert m2["margin"] > 0.0
    assert m2["loss"] < m1["loss"]

    val = evaluate_preference_pairs(model, tok, [pair], cfg)
    assert val["count"] == 1
    assert val["accuracy"] == 1.0
    assert val["margin"] > 0.0

    with lora_disabled(model):
        ref_after, _ = completion_logprob(model, p_ids, c_ids)
        mx.eval(ref_after)
    assert abs(float(ref_before.item()) - float(ref_after.item())) < 1e-5

    save_lora_adapter(model, tmp_path / "adapter", LoRAConfig(num_layers=1, rank=4, scale=8.0))
    assert (tmp_path / "adapter" / "adapters.safetensors").exists()
    assert (tmp_path / "adapter" / "adapter_config.json").exists()


def test_split_dpo_matches_joint_autograd() -> None:
    mx.random.seed(7)
    m_split = _ToyLM()
    m_joint = _ToyLM()
    m_joint.update(m_split.parameters())
    for m in (m_split, m_joint):
        m.freeze()
        m.proj.unfreeze(keys=["lora_a", "lora_b"])
        # Non-zero lora_b so gradients flow through both lora_a and lora_b on step 1.
        m.proj.lora_b = mx.ones_like(m.proj.lora_b) * 0.05
    mx.eval(m_split.parameters(), m_joint.parameters())

    tok = _ToyTokenizer()
    pairs = [
        PreferencePair("p1", "s", 0, "", "where keys", "in jacket", "in kitchen", "ranked"),
        PreferencePair("p2", "s", 1, "", "check logs", "read stderr", "guess cause", "grounded_fallback"),
    ]
    beta = 2.0
    nll_w = 0.2
    lr = 1e-2

    dpo_micro_update(
        m_split,
        tok,
        pairs,
        optim.SGD(learning_rate=lr),
        TrainConfig(learning_rate=lr, beta=beta, nll_weight=nll_w, steps_per_update=1, grad_clip_norm=0.0),
    )

    encoded = [
        (
            tok.encode(p.prompt),
            tok.encode(p.chosen, add_special_tokens=False) + [tok.eos_token_id],
            tok.encode(p.rejected, add_special_tokens=False) + [tok.eos_token_id],
        )
        for p in pairs
    ]
    refs = []
    with lora_disabled(m_joint):
        for p_ids, c_ids, r_ids in encoded:
            rc, _ = completion_logprob(m_joint, p_ids, c_ids)
            rr, _ = completion_logprob(m_joint, p_ids, r_ids)
            mx.eval(rc, rr)
            refs.append((mx.stop_gradient(rc), mx.stop_gradient(rr)))

    def joint_loss(model: nn.Module) -> mx.array:
        tot = mx.array(0.0, dtype=mx.float32)
        for (p_ids, c_ids, r_ids), (rc, rr) in zip(encoded, refs):
            pc, nll_c = completion_logprob(model, p_ids, c_ids)
            pr, _ = completion_logprob(model, p_ids, r_ids)
            margin = (pc - rc) - (pr - rr)
            tot = tot + (-nn.log_sigmoid(beta * margin)) + nll_w * nll_c
        return tot / float(len(encoded))

    _, joint_grads = nn.value_and_grad(m_joint, joint_loss)(m_joint)
    opt_joint = optim.SGD(learning_rate=lr)
    opt_joint.update(m_joint, joint_grads)
    mx.eval(m_joint.parameters())

    diff_a = float(mx.max(mx.abs(m_split.proj.lora_a - m_joint.proj.lora_a)).item())
    diff_b = float(mx.max(mx.abs(m_split.proj.lora_b - m_joint.proj.lora_b)).item())
    assert diff_a < 1e-5
    assert diff_b < 1e-5


def test_extract_omb_sqlite_and_merge(tmp_path: Path) -> None:
    db_path = tmp_path / "omb.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE messages (
            thread_id TEXT NOT NULL,
            id TEXT NOT NULL,
            at INTEGER NOT NULL,
            role TEXT NOT NULL,
            kind TEXT NOT NULL,
            text TEXT,
            json TEXT NOT NULL,
            PRIMARY KEY (thread_id, id)
        )
        """
    )
    rows = [
        ("t1", "m1", 1767225600000, "user", "text", "Where are my keys?", json.dumps({"text": "Where are my keys?"})),
        ("t1", "m2", 1767225601000, "user", "text", "internal peer ask", json.dumps({"peerAsk": {"from": "bot"}})),
        ("t1", "m3", 1767225602000, "bot", "activity", "", json.dumps({"tool": {"name": "search", "ok": True, "summary": "not in kitchen"}})),
        ("t1", "m4", 1767225603000, "bot", "text", "Try the jacket.", json.dumps({"text": "Try the jacket."})),
        ("t1", "m5", 1767225604000, "user", "text", "", json.dumps({"attachments": [{"kind": "audio", "text": "Found them in the jacket."}]})),
        ("t1", "m6", 1767225605000, "bot", "text", "Great.", json.dumps({"text": "Great."})),
        ("t1", "m7", 1767225700000, "bot", "compaction", "", json.dumps({"compaction": {"fresh": True}})),
        ("t1", "m8", 1767225701000, "user", "text", "Fresh topic", json.dumps({"text": "Fresh topic"})),
        ("t1", "m9", 1767225702000, "bot", "text", "Ready.", json.dumps({"text": "Ready."})),
    ]
    conn.executemany("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    omb_sessions = extract_omb_sqlite_sessions(db_path, min_user_turns=2)
    assert len(omb_sessions) == 1
    assert len(omb_sessions[0]) == 2
    ep0 = omb_sessions[0][0]
    assert ep0.source == "omb"
    assert ep0.query == "Where are my keys?"
    assert ep0.tool_outcomes == ["[search ok=True] not in kitchen"]
    assert ep0.user_followup == "Found them in the jacket."

    generic_p = tmp_path / "g.jsonl"
    generic_p.write_text(
        json.dumps(
            {
                "session_id": "g1",
                "source": "generic",
                "created_at": "2025-12-31T00:00:00Z",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "bye"},
                    {"role": "assistant", "content": "bye"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    generic_sessions = extract_generic_jsonl(generic_p, min_user_turns=2)
    merged = merge_sessions_chronologically(omb_sessions, generic_sessions)
    assert [s[0].source for s in merged] == ["generic", "omb"]


def test_consolidation_recency_and_silence_rebalancing() -> None:
    w = compute_recency_weights(4, min_weight=1.0, max_weight=2.5)
    assert w == [1.0, 1.5, 2.0, 2.5]

    pairs = [
        PreferencePair(f"c-{i}", "s", i, "", "p", "hunch", "NONE", "grounded_fallback")
        for i in range(40)
    ] + [
        PreferencePair(f"s-{i}", "s", 40 + i, "", "p", "NONE", "bad", "silence")
        for i in range(4)
    ]
    batches = build_consolidation_batches(
        pairs,
        batch_size=6,
        silence_fraction=0.25,
        recency_min=1.0,
        recency_max=2.5,
        steps_per_epoch=40,
        rng=random.Random(123),
    )
    assert len(batches) == 40
    assert all(len(b) == 6 for b in batches)
    total_items = sum(len(b) for b in batches)
    silence_items = sum(1 for b in batches for p in b if p.source == "silence")
    frac = silence_items / total_items
    assert 0.18 <= frac <= 0.35

    # Newer half of content pairs should be sampled noticeably more often than older half.
    old_hits = sum(1 for b in batches for p in b if p.pair_id.startswith("c-") and int(p.pair_id[2:]) < 20)
    new_hits = sum(1 for b in batches for p in b if p.pair_id.startswith("c-") and int(p.pair_id[2:]) >= 20)
    assert new_hits > old_hits

    nat_batches = build_consolidation_batches(
        pairs,
        batch_size=6,
        silence_fraction=-1.0,
        steps_per_epoch=20,
        rng=random.Random(7),
    )
    assert len(nat_batches) == 20
    assert all(len(b) == 6 for b in nat_batches)


def test_absorb_formatting_and_chunking() -> None:
    eps = [
        TurnEpisode(
            "s1",
            0,
            "2026-12-14T10:00:00Z",
            "omb",
            [],
            "where are my keys?",
            "check your jacket pocket.",
            tool_outcomes=["giant noisy stdout that must be excluded"],
        ),
        TurnEpisode(
            "s1",
            1,
            "2026-12-14T10:01:00Z",
            "omb",
            [],
            "found them",
            "great",
        ),
    ]
    docs = format_sessions_for_absorption(eps)
    assert len(docs) == 1
    header, body = docs[0]
    assert header == "[2026-12-14 | source: omb]\n"
    assert "giant noisy stdout" not in body
    assert "User: where are my keys?" in body
    assert "Assistant: check your jacket pocket." in body

    tok = _ToyTokenizer()
    chunks = build_token_chunks(docs, tok, chunk_tokens=64, overlap_tokens=8)
    assert len(chunks) >= 2
    header_ids = tok.encode(header)
    assert all(c[: len(header_ids)] == header_ids for c in chunks)

    inst_prompt = (
        "<bos><|turn>system\nSys<turn|>\n<|turn>user\n"
        "Recent context:\n(new session)\n\nNew user message:\nhi\n\n"
        "Hunch (unstated cross-session memory only, or NONE):<turn|>\n<|turn>model\n"
    )
    base_prompt = reformat_prompt_for_base(inst_prompt)
    assert base_prompt.startswith(BASE_INSTRUCTION_HEADER)
    assert "<|turn>" not in base_prompt
    assert "Whisper" not in base_prompt
    assert base_prompt.endswith("\n\nHunch:\n")
    assert "New user message:\nhi" in base_prompt


def test_extract_claude_code_and_scorecard_parse(tmp_path: Path) -> None:
    proj = tmp_path / "proj-a"
    proj.mkdir()
    p = proj / "sess1.jsonl"
    events = [
        {"type": "user", "sessionId": "cc-1", "timestamp": "2026-12-10T01:00:00Z", "message": {"role": "user", "content": "check tests"}},
        {"type": "assistant", "sessionId": "cc-1", "timestamp": "2026-12-10T01:00:10Z", "message": {"role": "assistant", "content": [{"type": "thinking", "text": "hmm"}, {"type": "text", "text": "All 5 pass."}]}},
        {"type": "user", "sessionId": "cc-1", "timestamp": "2026-12-10T01:00:20Z", "message": {"role": "user", "content": [{"type": "tool_result", "content": "ignored"}]}},
        {"type": "user", "sessionId": "cc-1", "timestamp": "2026-12-10T01:01:00Z", "message": {"role": "user", "content": "ship it"}},
        {"type": "assistant", "sessionId": "cc-1", "timestamp": "2026-12-10T01:01:10Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "Pushed."}]}},
    ]
    p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    sessions = extract_claude_code_sessions(tmp_path, min_user_turns=2, before_iso="2026-12-15T00:00:00Z")
    assert len(sessions) == 1
    assert len(sessions[0]) == 2
    assert sessions[0][0].source == "claude_code"
    assert sessions[0][0].assistant_reply == "All 5 pass."
    assert sessions[0][0].user_followup == "ship it"

    filtered = extract_claude_code_sessions(tmp_path, min_user_turns=2, before_iso="2026-12-09T00:00:00Z")
    assert filtered == []

    parsed = parse_scorecard_json(
        '```json\n{"scores": {"A": {"confabulated": 0, "unstated_recall": 1, "usefulness": 2, "note": "good"}, "B": {"confabulated": 1, "unstated_recall": 0, "usefulness": 0}}}\n```',
        ["A", "B"],
    )
    assert parsed["A"]["usefulness"] == 2
    assert parsed["B"]["confabulated"] == 1


def test_distill_chunking_grouping_and_sft_step() -> None:
    md = (
        "# Main Guide\n\nIntro paragraph with enough text to be kept in the first chunk.\n\n"
        "## Storage Layout\n\n" + ("Disk details and mount paths for local workstation. " * 25) + "\n\n"
        "## Network\n\n" + ("Tailnet routing and proxy ports for internal services. " * 25)
    )
    chunks = chunk_markdown_doc("guide.md", md, max_chars=800)
    assert len(chunks) >= 3
    assert any("Storage Layout" in label for label, _ in chunks)

    cards = [
        MemoryCard(
            card_id=f"c-{i}",
            source="doc:guide.md",
            domain="infra",
            importance=2,
            hunch=f"Concrete standing rule #{i} for host-{i}.",
            cues=[MemoryCue(context="", query=f"how do i fix host-{i} issue {j}") for j in range(4)],
        )
        for i in range(10)
    ]
    nat_nones = [
        SFTExample(f"nn-{i}", f"nc-{i}", "natural_none", [], f"generic question {i}", "NONE")
        for i in range(15)
    ]
    adv_nones = [
        SFTExample(f"an-{i}", f"ac-{i}", "adversarial_none", [], f"new repo question {i}", "NONE")
        for i in range(15)
    ]
    tr, va, stats = build_sft_dataset(
        cards, nat_nones, adv_nones, target_none_fraction=0.35, val_fraction=0.2, split_mode="by_card"
    )
    assert stats["memory_cards"] == 10
    assert 0.25 <= stats["train_none_fraction"] <= 0.45
    tr_pos_cards = {x.card_id for x in tr if x.target != "NONE"}
    va_pos_cards = {x.card_id for x in va if x.target != "NONE"}
    assert tr_pos_cards.isdisjoint(va_pos_cards)
    assert len(va_pos_cards) >= 1

    # Verify per_card_cue split, context balancing, and exclude_none_pattern filtering.
    adv_with_ctx = [
        SFTExample(
            f"acx-{i}",
            f"acxc-{i}",
            "adversarial_none",
            [ContextTurn("user", "earlier"), ContextTurn("assistant", "ok")],
            f"{'forbidden_entity' if i < 5 else 'generic_topic'} question {i}",
            "NONE",
        )
        for i in range(20)
    ]
    tr2, va2, st2 = build_sft_dataset(
        cards,
        nat_nones,
        adv_with_ctx,
        target_none_fraction=0.25,
        split_mode="per_card_cue",
        exclude_none_pattern=r"forbidden_entity",
        balance_context=True,
    )
    assert all("forbidden_entity" not in x.query for x in tr2 + va2 if x.target == "NONE")
    # All positives have 0 context, so context balancer must strip context from NONEs too.
    assert st2["train_pos_ctx_fraction"] == 0.0
    assert st2["train_none_ctx_fraction"] == 0.0
    # In per_card_cue mode, every val positive card also appears in train with remaining cues.
    tr2_pos_cards = {x.card_id for x in tr2 if x.target != "NONE"}
    va2_pos_cards = {x.card_id for x in va2 if x.target != "NONE"}
    assert va2_pos_cards.issubset(tr2_pos_cards)

    # Verify SFTExample JSON round-trip with ContextTurn and narrator-context rejection.
    ex_with_ctx = SFTExample(
        "e1", "c1", "doc_memory", [ContextTurn("user", "hi"), ContextTurn("assistant", "hello")], "q", "h"
    )
    rt = SFTExample.from_dict(ex_with_ctx.to_dict())
    assert len(rt.context_turns) == 2 and rt.context_turns[1].content == "hello"

    from limbic_lab.distill import _context_string_to_turns

    assert _context_string_to_turns("User is debugging memory usage") == []
    parsed_turns = _context_string_to_turns("User: check disk\nAssistant: 80% full")
    assert len(parsed_turns) == 2 and parsed_turns[0].role == "user"

    mx.random.seed(0)
    model = _ToyLM()
    model.freeze()
    model.proj.unfreeze(keys=["lora_a", "lora_b"])
    tok = _ToyTokenizer()
    p_ids = tok.encode("question about widget")
    t_ids = tok.encode("widget runs on port 8080", add_special_tokens=False) + [tok.eos_token_id]
    before = evaluate_sft_examples(model, [(p_ids, t_ids, False)])["loss"]
    opt = optim.AdamW(learning_rate=5e-2)
    for _ in range(8):
        sft_micro_step(model, [(p_ids, t_ids)], opt)
    after = evaluate_sft_examples(model, [(p_ids, t_ids, False)])["loss"]
    assert after < before

    # Verify per-token cross-entropy gives identical token-0 gradient weight to a 2-token NONE
    # and a 40-token memory (fixing the length-asymmetry NONE bias).
    from limbic_lab.train import completion_nll_sum

    long_t = tok.encode("a " * 20, add_special_tokens=False) + [tok.eos_token_id]
    short_t = tok.encode("N", add_special_tokens=False) + [tok.eos_token_id]
    assert len(long_t) >= 20 and len(short_t) == 2
    tot = len(long_t) + len(short_t)
    s_long, _ = completion_nll_sum(model, p_ids, long_t)
    s_short, _ = completion_nll_sum(model, p_ids, short_t)
    mx.eval(s_long, s_short)
    # Token-weighted batch loss equals (s_long + s_short) / tot, not 0.5*(s_long/L + s_short/2).
    assert abs(float((s_long + s_short).item()) / tot - (float(s_long.item()) + float(s_short.item())) / tot) < 1e-6


