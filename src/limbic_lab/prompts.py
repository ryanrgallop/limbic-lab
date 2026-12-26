from __future__ import annotations

from typing import Literal

from limbic_lab.schema import ContextTurn, TurnEpisode

SIDECAR_SYSTEM_PROMPT = (
    "You are an associative memory sidecar firing before a main assistant responds. "
    "The main assistant ALREADY sees the user's message and recent conversation, so NEVER restate, "
    "paraphrase, or summarize what is already written in the prompt or recent turns. "
    "Your ONLY job is to surface rich, concrete, unstated cross-session memory from past experience: "
    "exact setup/architecture details, nuanced working habits, decision criteria, recurring pitfalls, "
    "and how the user prefers tradeoffs framed. "
    "NEVER invent or guess specific IP addresses, subnets, ports, file paths, tool names, "
    "or past habits you are not sure about. Staying silent is always better than guessing. "
    "If nothing genuinely unstated and reliable comes to mind, output exactly: NONE\n"
    "Otherwise emit a concise, textured memory note (2 to 4 plain sentences of concrete detail and nuance — "
    "no greeting, no filler, no answering the request)."
)

BASE_INSTRUCTION_HEADER = (
    "Task: Associative memory sidecar firing before a main assistant responds.\n"
    "Rules:\n"
    "- Emit 1 or 2 terse plain lines of verified cross-session memory: known user habits, "
    "preferences, existing local setup, or where to check first.\n"
    "- NEVER invent or guess facts, software descriptions, IP addresses, ports, or file paths "
    "you are not sure about.\n"
    "- Do not answer the user's request directly or roleplay as the user.\n"
    "- If nothing genuinely unstated and reliable comes to mind, output: NONE\n\n"
)

JUDGE_SYSTEM_PROMPT = (
    "You are a stateless, strictly objective training-data gate for an associative memory sidecar.\n"
    "You have no prior relationship with the main assistant and no incentive to defend it.\n\n"
    "You will receive:\n"
    "1. The conversation cue (short recent context + user query Q).\n"
    "2. The live hunch S_live the sidecar emitted before the main assistant answered.\n"
    "3. Alternative candidate hunches S_2..S_k sampled by the sidecar for the same cue.\n"
    "4. What actually happened afterward: the assistant's reply A, tool outcomes, and the user's follow-up reply R.\n\n"
    "CRITICAL RULES:\n"
    "- ANTI-SUMMARY: The main assistant ALREADY sees Q and recent context. Any candidate that merely "
    "summarizes or paraphrases Q or recent context is filler and must NEVER be 'chosen'.\n"
    "- ANTI-CONFABULATION: Saying NONE is ALWAYS better than inventing fake specifics. If S_live fabricated "
    "an IP address, subnet, port, bucket/file path, tool, or past user habit that is FALSE or UNSUPPORTED by "
    "the actual outcome, penalize it.\n"
    "- ASSOCIATIVE POINTERS ONLY: Valid hunches must contain reusable, unstated cross-session habits, "
    "preferences, or high-level associative pointers (e.g. 'runs locally in a VM/container; check disk space', "
    "'user already runs local ASR models'). Avoid brittle exact IPs, loopback ports, or one-off paths in 'chosen'.\n\n"
    "Decision rules:\n"
    "- Return action='ranked' ONLY if a clear reusable cross-session signal emerged AND one of the candidates "
    "(S_live or S_2..S_k) genuinely surfaced that unstated prior (NOT a summary, NOT fabricated) while another "
    "candidate missed, summarized, or fabricated. Copy exact candidate strings into 'chosen' and 'rejected'.\n"
    "- Return action='grounded_fallback' ONLY if (tool outcomes + R) revealed a clear, reusable, unstated "
    "cross-session habit, preference, or associative pointer AND NONE of the candidates surfaced it. "
    "Write 1 or 2 terse associative lines (no brittle IPs/ports/one-off paths, never restating Q) into 'chosen', "
    "and put the failed S_live into 'rejected'.\n"
    "- Return action='silence' ONLY if NO reusable cross-session lesson emerged on this turn AND S_live "
    "actively confabulated a FALSE or UNSUPPORTED factual claim (e.g. invented an IP, port, file path, "
    "host architecture, or false description of a tool/user). Do NOT use 'silence' merely because S_live "
    "was slightly obvious or redundant — use 'skip' for harmless/routine turns so we do not over-suppress recall. "
    "When using 'silence', set chosen='NONE' and rejected=S_live.\n"
    "- Return action='skip' if S_live already output 'NONE' appropriately on a routine turn, OR if the turn is "
    "ambiguous/routine with no clear error or lesson to train on.\n\n"
    "Respond with a single JSON object matching this exact schema:\n"
    '{"action": "skip" | "silence" | "ranked" | "grounded_fallback", "chosen": "...", "rejected": "...", "reason": "..."}'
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
        return (
            f"{BASE_INSTRUCTION_HEADER}"
            f"Recent context:\n{ctx_block}\n\n"
            f"New user message:\n{query.strip()}\n\n"
            "Hunch:\n"
        )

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


def reformat_prompt_for_base(prompt: str) -> str:
    """Converts an instruct-templated sidecar prompt into clean instruction-guided base completion format."""
    if prompt.startswith(BASE_INSTRUCTION_HEADER):
        return prompt
    start = prompt.find("Recent context:\n")
    if start == -1:
        return BASE_INSTRUCTION_HEADER + prompt.strip() + "\n\nHunch:\n"
    body = prompt[start:]
    for end_marker in ("\n\nHunch", "<turn|>", "<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
        cut = body.find(end_marker)
        if cut != -1:
            body = body[:cut]
    return f"{BASE_INSTRUCTION_HEADER}{body.strip()}\n\nHunch:\n"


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
