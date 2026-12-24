from __future__ import annotations

from typing import Literal

from limbic_lab.schema import ContextTurn, TurnEpisode

SIDECAR_SYSTEM_PROMPT = (
    "You are a bare associative memory sidecar firing before a main assistant responds. "
    "The main assistant ALREADY sees the user's message and recent conversation, so NEVER restate, "
    "paraphrase, or summarize what is already written in the prompt or recent turns. "
    "Your ONLY job is to surface unstated cross-session memory from past experience: "
    "known user habits or preferences, existing tools/infrastructure the user already runs, "
    "recurring pitfalls, or a non-obvious place to check first. "
    "If nothing genuinely unstated comes to mind, output exactly: NONE\n"
    "Otherwise emit 1 or 2 terse plain lines (no greeting, no filler, no answering the request)."
)

BASE_FEW_SHOT_PREFIX = (
    "Task: Surface only unstated cross-session memory (habits, existing setup, recurring pitfalls) "
    "that is NOT already in the prompt. Never summarize the prompt. If nothing unstated applies, output NONE.\n\n"
    "Recent context:\n(new session)\n"
    "New user message: Can you install a local transcription tool for this video editor?\n"
    "Hunch:\n"
    "- User already runs local ASR/transcription models on this machine; avoid pushing a duplicate Whisper setup.\n\n"
    "Recent context:\n(new session)\n"
    "New user message: What is 17 * 24?\n"
    "Hunch:\n"
    "NONE\n\n"
)

JUDGE_SYSTEM_PROMPT = (
    "You are a stateless, strictly objective training-data gate for an associative memory sidecar.\n"
    "You have no prior relationship with the main assistant and no incentive to defend it.\n\n"
    "You will receive:\n"
    "1. The conversation cue (short recent context + user query Q).\n"
    "2. The live hunch S_live the sidecar emitted before the main assistant answered.\n"
    "3. Alternative candidate hunches S_2..S_k sampled by the sidecar for the same cue.\n"
    "4. What actually happened afterward: the assistant's reply A, tool outcomes, and the user's follow-up reply R.\n\n"
    "CRITICAL ANTI-SUMMARY RULE:\n"
    "- The main assistant ALREADY sees Q and the recent context. Any candidate that merely summarizes, "
    "restates, or paraphrases Q or the recent context is USELESS filler and must NEVER be 'chosen'.\n"
    "- Valid hunches must contain UNSTATED cross-session knowledge: a durable user preference/aversion, "
    "an existing tool/setup/environment fact, a recurring pitfall, or a non-obvious check that was NOT "
    "already stated in the cue.\n\n"
    "Decision rules:\n"
    "- Return action='skip' for routine turns, ambiguous replies, or turns where no clear unstated "
    "cross-session fact, preference, or pitfall was revealed by (tool outcomes + R). Most turns (~60-80%) "
    "should be skipped.\n"
    "- Return action='ranked' ONLY if a clear unstated cross-session signal emerged AND one of the candidates "
    "(S_live or S_2..S_k) genuinely surfaced that unstated prior (NOT a summary) while another candidate "
    "missed, summarized, or misled. Copy exact candidate strings into 'chosen' and 'rejected'.\n"
    "- Return action='grounded_fallback' ONLY if (tool outcomes + R) revealed a clear, reusable, unstated "
    "cross-session fact, setup constraint, or user preference AND NONE of the candidates surfaced it. "
    "Write 1 or 2 terse lines strictly grounded in that verified unstated takeaway (never restating Q, "
    "never leaking unlearnable one-off future details) into 'chosen', and put the failed S_live into 'rejected'.\n\n"
    "Respond with a single JSON object matching this exact schema:\n"
    '{"action": "skip" | "ranked" | "grounded_fallback", "chosen": "...", "rejected": "...", "reason": "..."}'
)


def _trim_text(text: str, max_chars: int) -> str:
    clean = text.strip()
    if max_chars <= 0 or len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def render_context(
    context_turns: list[ContextTurn],
    max_turns: int = 2,
    max_chars: int = 1200,
) -> str:
    if not context_turns or max_turns == 0:
        return "(new session)"
    window = context_turns[-max_turns:] if max_turns > 0 else context_turns
    per_turn_cap = max(120, max_chars // max(len(window), 1)) if max_chars > 0 else 0
    lines: list[str] = []
    for turn in window:
        label = "User" if turn.role == "user" else "Assistant"
        body = _trim_text(turn.content, per_turn_cap) if per_turn_cap else turn.content.strip()
        lines.append(f"{label}: {body}")
    rendered = "\n".join(lines)
    return _trim_text(rendered, max_chars) if max_chars > 0 else rendered


def format_sidecar_prompt(
    context_turns: list[ContextTurn],
    query: str,
    tokenizer=None,
    mode: Literal["instruct", "base"] = "instruct",
    max_context_turns: int = 2,
    max_context_chars: int = 1200,
) -> str:
    ctx_block = render_context(
        context_turns,
        max_turns=max_context_turns,
        max_chars=max_context_chars,
    )
    user_payload = (
        f"Recent context:\n{ctx_block}\n\n"
        f"New user message:\n{query.strip()}\n\n"
        "Hunch (unstated cross-session memory only, or NONE):"
    )
    if mode == "base":
        return BASE_FEW_SHOT_PREFIX + user_payload + "\n"

    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": SIDECAR_SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ]
        for kwargs in (
            {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
            {"tokenize": False, "add_generation_prompt": True},
        ):
            try:
                return tokenizer.apply_chat_template(messages, **kwargs)
            except Exception:
                continue
        messages = [
            {
                "role": "user",
                "content": f"{SIDECAR_SYSTEM_PROMPT}\n\n{user_payload}",
            }
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return f"{SIDECAR_SYSTEM_PROMPT}\n\n{user_payload}\n"


def build_judge_messages(
    episode: TurnEpisode,
    live_hunch: str,
    candidate_hunches: list[str],
    max_context_turns: int = 2,
    max_context_chars: int = 1200,
) -> list[dict[str, str]]:
    ctx_block = render_context(
        episode.context_turns,
        max_turns=max_context_turns,
        max_chars=max_context_chars,
    )
    candidates_block = [f"[S_live]\n{live_hunch.strip()}"]
    for idx, cand in enumerate(candidate_hunches, start=2):
        candidates_block.append(f"[S_{idx}]\n{cand.strip()}")

    tools_block = (
        "\n---\n".join(episode.tool_outcomes)
        if episode.tool_outcomes
        else "(none)"
    )

    user_content = (
        f"=== CUE ===\n"
        f"Recent context:\n{ctx_block}\n\n"
        f"User query (Q):\n{episode.query.strip()}\n\n"
        f"=== SIDECAR CANDIDATES ===\n"
        + "\n\n".join(candidates_block)
        + f"\n\n=== ACTUAL OUTCOME ===\n"
        f"Main assistant reply (A):\n{episode.assistant_reply.strip() or '(none)'}\n\n"
        f"Tool outcomes:\n{tools_block}\n\n"
        f"User follow-up reply (R):\n{episode.user_followup.strip() or '(end of session)'}\n"
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
