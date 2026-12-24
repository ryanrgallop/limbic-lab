from __future__ import annotations

from typing import Literal

from limbic_lab.schema import ContextTurn, TurnEpisode

SIDECAR_SYSTEM_PROMPT = (
    "You are an associative memory sidecar running before a main assistant answers. "
    "Given recent conversation context and the user's new message, emit a short, "
    "unverified associative hunch: 1 to 3 concise bullet lines pointing out likely "
    "context, recurring habits, past pitfalls, or where to check first. "
    "Do not answer the user's request directly, do not greet the user, and keep it brief."
)

BASE_FEW_SHOT_PREFIX = (
    "Task: Before answering a user's message, surface a brief associative hunch "
    "(1 to 3 short bullet lines) noting likely context, habits, or pitfalls to check.\n\n"
    "Recent context:\n"
    "User: Did the nightly job run?\n"
    "Assistant: Checking logs now.\n"
    "New user message: Why is the report empty?\n"
    "Hunch:\n"
    "- Check whether the upstream export arrived late before blaming the parser.\n"
    "- User prefers seeing the raw counts and timestamps rather than a guess.\n\n"
)

JUDGE_SYSTEM_PROMPT = (
    "You are a stateless, strictly objective training-data gate for an associative memory sidecar.\n"
    "You have no prior relationship with the main assistant and no incentive to defend it.\n\n"
    "You will receive:\n"
    "1. The conversation cue (recent turns + user query Q).\n"
    "2. The live hunch S_live the sidecar emitted before the main assistant answered.\n"
    "3. Alternative candidate hunches S_2..S_k sampled by the sidecar for the same cue.\n"
    "4. What actually happened afterward: the assistant's reply A, any tool outcomes, and the user's follow-up reply R.\n\n"
    "Your job is to decide whether this turn contains a CLEAR, LEARNABLE signal for the sidecar.\n\n"
    "Rules:\n"
    "- Return action='skip' for routine chatter, ambiguous replies, or turns where no clear hit, miss, "
    "correction, preference, or reusable associative fact emerged.\n"
    "- Return action='ranked' if there is a clear signal AND one of the provided candidates (S_live or S_2..S_k) "
    "meaningfully aligns with what turned out to be true or useful while another candidate missed or misled. "
    "Copy the exact winning candidate into 'chosen' and the worst/misleading candidate into 'rejected'.\n"
    "- Return action='grounded_fallback' ONLY if there is a clear verified miss or explicit user correction "
    "AND NONE of the candidates covered the verified fact or preference. Write a concise 1 to 3 bullet hunch "
    "strictly grounded in the verified outcome (no mind-reading or unlearnable future specifics) into 'chosen', "
    "and put the failed live hunch S_live into 'rejected'.\n\n"
    "Respond with a single JSON object matching this exact schema:\n"
    '{"action": "skip" | "ranked" | "grounded_fallback", "chosen": "...", "rejected": "...", "reason": "..."}'
)


def render_context(context_turns: list[ContextTurn], max_turns: int = 6) -> str:
    if not context_turns:
        return "(new session)"
    window = context_turns[-max_turns:] if max_turns > 0 else context_turns
    lines: list[str] = []
    for turn in window:
        label = "User" if turn.role == "user" else "Assistant"
        lines.append(f"{label}: {turn.content.strip()}")
    return "\n".join(lines)


def format_sidecar_prompt(
    context_turns: list[ContextTurn],
    query: str,
    tokenizer=None,
    mode: Literal["instruct", "base"] = "instruct",
    max_context_turns: int = 6,
) -> str:
    ctx_block = render_context(context_turns, max_turns=max_context_turns)
    user_payload = (
        f"Recent context:\n{ctx_block}\n\n"
        f"New user message:\n{query.strip()}\n\n"
        "Hunch:"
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
    max_context_turns: int = 6,
) -> list[dict[str, str]]:
    ctx_block = render_context(episode.context_turns, max_turns=max_context_turns)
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
