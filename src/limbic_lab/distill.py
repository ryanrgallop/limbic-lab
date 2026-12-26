from __future__ import annotations

import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import httpx

from limbic_lab.judge import _CODE_FENCE_RE, sanitize_judge_text
from limbic_lab.prompts import render_context
from limbic_lab.schema import ContextTurn, TurnEpisode

IMPORTANCE_CUE_COUNTS = {0: 0, 1: 2, 2: 5, 3: 9}

DOC_DISTILL_SYSTEM_PROMPT = (
    "You distill reference documents into an associative memory bank for a small sidecar model "
    "that fires a rich, concrete memory note BEFORE a main assistant answers a user's message.\n\n"
    "Given a section of a document, extract 0 to 4 durable, high-value, concrete memories.\n"
    "STRICT QUALITY RULES:\n"
    "- CONCRETE & TEXTURED: Every memory must carry real operational substance — exact system/project names, "
    "how components interact, standing constraints/gotchas, and practical implications for how to handle "
    "related requests. NEVER write vague platitudes like 'User has a local setup', 'User is a developer', "
    "or 'Check the docs first'.\n"
    "- DEPTH OVER STUBS: Write 2 to 4 dense plain sentences (~35 to 110 words) with real texture and nuance "
    "(what the setup/rule is, why it matters or what breaks if ignored, and where to look first). "
    "No markdown headers, no filler, no greeting.\n"
    "- SKIP EPHEMERAL NOISE: Ignore one-off past log timestamps or resolved single-day incidents unless they "
    "established a standing rule or recurring pitfall.\n"
    "- IMPORTANCE TIER (controls how many cue variations we train):\n"
    "    1 = useful niche detail (generate 2 cues)\n"
    "    2 = recurring operational fact, workflow, or standing preference (generate 5 cues)\n"
    "    3 = core system topology, primary hardware/repos, hard rules, or core identity/goals (generate 9 cues)\n"
    "- MESSY REALISTIC CUES: Write user cues the way a real human actually types in chat — short, "
    "casual, often lowercase, incomplete, and implicit. NEVER write textbook quiz questions.\n"
    "  Across the cues for a memory, mix:\n"
    "  * direct mentions using the real project/host/tool name,\n"
    "  * aliases or casual shorthand (without naming the exact entity),\n"
    "  * symptom-only / problem queries where the memory is the missing context,\n"
    "  * ~20% short-context follow-ups: set 'context' to an actual 1-turn dialogue formatted as "
    "'User: <msg>\\nAssistant: <reply>' (NEVER third-person narration like 'User is doing X'); "
    "leave 'context' as empty string \"\" for the other ~80%.\n"
    "- NEVER LEAK THE MEMORY INTO THE CUE: The memory must remain genuinely UNSTATED by the cue.\n\n"
    "Respond ONLY with a single JSON object:\n"
    '{"memories": [{"domain": "short_tag", "importance": 1|2|3, "hunch": "2-4 dense textured sentences", '
    '"cues": [{"context": "", "query": "messy realistic user message"}]}]}'
)

SESSION_DISTILL_SYSTEM_PROMPT = (
    "You distill an ENTIRE past conversation session into nuanced, living associative memories "
    "for a small sidecar model that fires BEFORE a main assistant answers future messages.\n\n"
    "You are looking specifically for the concrete setup details AND subtle working habits, pushbacks, "
    "decision criteria, aesthetic/engineering instincts, and hard-won lessons that are impractical to "
    "capture in static bullet-point notes.\n\n"
    "Read the whole session arc (especially mid- and late-session turns where the user pushes back, "
    "chooses between tradeoffs, corrects the assistant, or clarifies how they actually work) and extract "
    "0 to 4 durable, textured memories.\n"
    "STRICT QUALITY RULES:\n"
    "- TEXTURE & NUANCE: Write 2 to 4 dense plain sentences (~40 to 120 words) per memory. Capture not just "
    "the bare fact, but the nuance: exact repos/hosts/tools involved, what tradeoff or pitfall surfaced, "
    "how the user reacts or thinks about it, and what the main assistant should keep in mind next time.\n"
    "- ZERO GENERIC PLATITUDES: Never output shallow lines like 'User prefers concrete answers' or "
    "'User has a local setup'. If a session is routine or one-off with no durable lesson, return "
    '{"memories": [], "routine_queries": ["up to 2 real queries from the session where NONE is appropriate"]}.\n'
    "- IMPORTANCE TIER:\n"
    "    1 = niche reusable detail or minor preference (generate 2 cues)\n"
    "    2 = concrete workflow nuance, project architecture lesson, or clear habit (generate 5 cues)\n"
    "    3 = major standing rule, recurring mental model, core stack detail, or strong preference (generate 8 cues)\n"
    "- MESSY REALISTIC CUES: Write varied, casual, real-chat user messages (aliases, symptom-only queries, "
    "implicit phrasing) that would trigger this memory in a future session without stating the memory itself. "
    "Leave 'context' as \"\" for ~80% of cues; if non-empty, write actual 'User: ...\\nAssistant: ...' "
    "dialogue (NEVER third-person narration).\n"
    "- Also optionally include 0 to 2 'routine_queries' (real user queries from this session that needed "
    "no cross-session memory, to use as natural NONE examples).\n\n"
    "Respond ONLY with a single JSON object:\n"
    '{"memories": [{"domain": "short_tag", "importance": 1|2|3, "hunch": "2-4 dense textured sentences", '
    '"cues": [{"context": "", "query": "..."}]}], "routine_queries": ["..."]}'
)

TRANSCRIPT_DISTILL_SYSTEM_PROMPT = (
    "You distill real past conversation turns into an associative memory bank for a small sidecar model "
    "that fires BEFORE a main assistant answers.\n\n"
    "You will see a conversation cue (short recent context + user query Q) and what ACTUALLY happened "
    "afterward (assistant reply A, tool outcomes, and user follow-up R).\n\n"
    "Decide if this turn reveals a concrete, durable, reusable cross-session memory about the user's "
    "actual setup, architecture, standing preferences, active projects, or recurring pitfalls.\n"
    "STRICT QUALITY RULES:\n"
    "- Set importance=0 if the turn is routine, one-off debugging, or only produces generic filler "
    "like 'User has a local setup' or 'User wants concrete help'.\n"
    "- Only set importance=1, 2, or 3 when there is a SPECIFIC, concrete, reusable unstated fact or "
    "behavioral rule that would meaningfully steer a future session:\n"
    "    1 = niche reusable detail (generate 2 varied cues)\n"
    "    2 = useful workflow, repo/tool relationship, or clear habit (generate 5 varied cues)\n"
    "    3 = core stack topology, hard standing rule, or major recurring pattern (generate 8 varied cues)\n"
    "- Include messy, casual, implicit user cues (covering aliases and symptom-only phrasings). "
    "Leave 'context' as \"\" for ~80% of cues; if non-empty, write actual 'User: ...\\nAssistant: ...' "
    "dialogue (NEVER third-person narration). The hunch MUST NOT simply restate the cue.\n"
    "- Keep the hunch to 1 or 2 terse plain lines (under 45 words). No brittle one-off log lines.\n\n"
    "Respond ONLY with a single JSON object:\n"
    '{"importance": 0|1|2|3, "domain": "short_tag", "hunch": "...", '
    '"cues": [{"context": "", "query": "..."}]}'
)

ADVERSARIAL_NONE_SYSTEM_PROMPT = (
    "You generate hard-negative ('NONE') training queries for an associative memory sidecar.\n"
    "The sidecar's biggest failure mode is guessing plausible-sounding facts when a user asks about "
    "a NEW or UNFAMILIAR repo, library, device, file, or one-off question that is NOT in its memory.\n\n"
    "You will receive a brief list of known domains/topics the user works in. Generate realistic, messy, "
    "casual user messages that overlap in tone and domain vocabulary (local setups, GitHub repos, "
    "Python packages, smart-home glitches, web scraping tools, real-estate questions, household tasks, "
    "new AI models/papers, general coding/math questions) BUT refer to novel, unfamiliar, or generic "
    "items where NO prior personal memory applies and the sidecar MUST stay silent (output NONE).\n"
    "Include ~25% with actual brief 'User: ...\\nAssistant: ...' dialogue in 'context' (never third-person narration) "
    "and ~75% with empty string \"\" in 'context' (new session).\n\n"
    "Respond ONLY with a single JSON object:\n"
    '{"nones": [{"context": "", "query": "messy realistic user message"}]}'
)

_GENERIC_PREFIXES = (
    "user has a local setup",
    "user is a developer",
    "user is looking for",
    "user wants to",
    "user has not mentioned",
    "check the docs first",
    "check the readme first",
)


@dataclass
class MemoryCue:
    context: str
    query: str

    def to_dict(self) -> dict:
        return {"context": self.context, "query": self.query}

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryCue":
        return cls(
            context=str(data.get("context") or "").strip(),
            query=str(data.get("query") or "").strip(),
        )


@dataclass
class MemoryCard:
    card_id: str
    source: str
    domain: str
    importance: int
    hunch: str
    cues: list[MemoryCue] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "card_id": self.card_id,
            "source": self.source,
            "domain": self.domain,
            "importance": self.importance,
            "hunch": self.hunch,
            "cues": [c.to_dict() for c in self.cues],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryCard":
        return cls(
            card_id=str(data["card_id"]),
            source=str(data.get("source") or ""),
            domain=str(data.get("domain") or "general"),
            importance=int(data.get("importance", 1)),
            hunch=str(data["hunch"]).strip(),
            cues=[MemoryCue.from_dict(c) for c in data.get("cues", [])],
        )


@dataclass
class SFTExample:
    example_id: str
    card_id: str
    kind: str  # "doc_memory" | "transcript_memory" | "natural_none" | "adversarial_none"
    context_turns: list[ContextTurn]
    query: str
    target: str
    source: str = ""

    def to_dict(self) -> dict:
        return {
            "example_id": self.example_id,
            "card_id": self.card_id,
            "kind": self.kind,
            "context_turns": [{"role": t.role, "content": t.content} for t in self.context_turns],
            "query": self.query,
            "target": self.target,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SFTExample":
        return cls(
            example_id=str(data["example_id"]),
            card_id=str(data["card_id"]),
            kind=str(data.get("kind") or "memory"),
            context_turns=[ContextTurn(role=t["role"], content=t["content"]) for t in data.get("context_turns", [])],
            query=str(data["query"]),
            target=str(data["target"]),
            source=str(data.get("source") or ""),
        )


def _hash_id(prefix: str, text: str) -> str:
    return f"{prefix}-{hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]}"


def _parse_json_object(raw: str) -> dict | None:
    text = raw.strip()
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_too_generic(hunch: str) -> bool:
    clean = " ".join(hunch.strip().lower().split())
    if len(clean) < 20:
        return True
    if clean == "none":
        return True
    for prefix in _GENERIC_PREFIXES:
        if clean.startswith(prefix) and len(clean) < 75:
            return True
    return False


def _context_string_to_turns(ctx: str) -> list[ContextTurn]:
    text = ctx.strip()
    if not text or text.lower() in {"(new session)", "none", "n/a"}:
        return []
    # Only accept real dialogue formatted with explicit User:/Assistant: markers;
    # drop third-person narrator summaries so training context matches live runtime format.
    if not re.search(r"(?im)^(user|assistant):", text):
        return []
    turns: list[ContextTurn] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("user:"):
            body = line[5:].strip()
            if body:
                turns.append(ContextTurn(role="user", content=body))
        elif low.startswith("assistant:"):
            body = line[10:].strip()
            if body:
                turns.append(ContextTurn(role="assistant", content=body))
        elif turns:
            turns[-1] = ContextTurn(
                role=turns[-1].role,
                content=turns[-1].content + " " + line,
            )
    return turns[-2:]


def chunk_markdown_doc(
    doc_name: str,
    text: str,
    max_chars: int = 2800,
    min_chars: int = 200,
) -> list[tuple[str, str]]:
    """Splits a markdown document by headings into self-contained (section_label, body) chunks."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    heading_stack: list[str] = []
    current_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        if body:
            label = f"{doc_name} :: {' > '.join(heading_stack)}" if heading_stack else doc_name
            sections.append((label, [body]))
        current_lines = []

    for line in lines:
        m = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
        if m:
            _flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(title)
            current_lines.append(line)
        else:
            current_lines.append(line)
    _flush()

    chunks: list[tuple[str, str]] = []
    for label, parts in sections:
        body = parts[0]
        if len(body) < min_chars:
            if chunks and chunks[-1][0].startswith(doc_name) and len(chunks[-1][1]) + len(body) + 2 <= max_chars:
                prev_label, prev_body = chunks[-1]
                chunks[-1] = (prev_label, prev_body + "\n\n" + body)
            elif len(body) >= 80:
                chunks.append((label, body))
            continue

        if len(body) <= max_chars:
            chunks.append((label, body))
            continue

        # Split oversized sections on paragraph boundaries.
        paras = re.split(r"\n\s*\n", body)
        buf = ""
        part_idx = 1
        for para in paras:
            if not para.strip():
                continue
            if len(para) > max_chars:
                if buf:
                    chunks.append((f"{label} (part {part_idx})", buf.strip()))
                    part_idx += 1
                    buf = ""
                for start in range(0, len(para), max_chars - 200):
                    seg = para[start : start + max_chars].strip()
                    if len(seg) >= 80:
                        chunks.append((f"{label} (part {part_idx})", seg))
                        part_idx += 1
                continue
            if buf and len(buf) + len(para) + 2 > max_chars:
                chunks.append((f"{label} (part {part_idx})", buf.strip()))
                part_idx += 1
                buf = para
            else:
                buf = f"{buf}\n\n{para}" if buf else para
        if buf.strip() and len(buf.strip()) >= 80:
            chunks.append((f"{label} (part {part_idx})", buf.strip()))

    return chunks


def _call_chat_llm(
    base_url: str,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    temperature: float = 0.3,
    timeout: float = 180.0,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": model,
        "messages": [
            {"role": m["role"], "content": sanitize_judge_text(m["content"])}
            for m in messages
        ],
        "temperature": temperature,
    }
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
    except httpx.HTTPError:
        return ""
    choices = body.get("choices") or []
    if not choices:
        return ""
    return str(choices[0].get("message", {}).get("content") or "")


def distill_docs_dir(
    docs_dir: Path,
    llm_url: str,
    llm_model: str,
    llm_api_key: str = "not-needed",
    max_chunks: int = 0,
    workers: int = 6,
) -> list[MemoryCard]:
    md_files = sorted(p for p in docs_dir.rglob("*.md") if p.is_file())
    work: list[tuple[str, str]] = []
    for path in md_files:
        rel = str(path.relative_to(docs_dir))
        text = path.read_text(encoding="utf-8", errors="replace")
        work.extend(chunk_markdown_doc(rel, text))

    if max_chunks > 0:
        work = work[:max_chunks]

    def _process(item: tuple[str, str]) -> list[MemoryCard]:
        label, body = item
        messages = [
            {"role": "system", "content": DOC_DISTILL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Document section: {label}\n\n---\n{body}\n---\n",
            },
        ]
        raw = _call_chat_llm(llm_url, llm_model, llm_api_key, messages, temperature=0.35)
        parsed = _parse_json_object(raw)
        if not parsed:
            return []
        cards: list[MemoryCard] = []
        for entry in parsed.get("memories") or []:
            if not isinstance(entry, dict):
                continue
            try:
                imp = int(entry.get("importance", 0))
            except (TypeError, ValueError):
                imp = 0
            imp = max(0, min(3, imp))
            if imp == 0:
                continue
            hunch = str(entry.get("hunch") or "").strip()
            if _is_too_generic(hunch):
                continue
            domain = str(entry.get("domain") or "general").strip()[:40]
            raw_cues = entry.get("cues") or []
            cues: list[MemoryCue] = []
            seen_q: set[str] = set()
            target_n = IMPORTANCE_CUE_COUNTS[imp]
            for c in raw_cues:
                if not isinstance(c, dict):
                    continue
                q = str(c.get("query") or "").strip()
                ctx = str(c.get("context") or "").strip()
                if not q or len(q) < 6:
                    continue
                key = q.lower()
                if key in seen_q:
                    continue
                seen_q.add(key)
                cues.append(MemoryCue(context=ctx, query=q))
                if len(cues) >= target_n:
                    break
            if not cues:
                continue
            cards.append(
                MemoryCard(
                    card_id=_hash_id("doc", f"{label}|{hunch}"),
                    source=f"doc:{label}",
                    domain=domain,
                    importance=imp,
                    hunch=hunch,
                    cues=cues,
                )
            )
        return cards

    cards_all: list[MemoryCard] = []
    if workers > 1 and len(work) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch in pool.map(_process, work):
                cards_all.extend(batch)
    else:
        for item in work:
            cards_all.extend(_process(item))
    return cards_all


def _render_session_transcript(
    session_eps: list[TurnEpisode],
    max_chars: int = 20000,
) -> str:
    """Renders a whole chronological session, keeping all user turns and condensed replies/tools."""
    if not session_eps:
        return ""
    header = f"Session: {session_eps[0].session_id} | source: {session_eps[0].source} | turns: {len(session_eps)}\n"
    n = len(session_eps)
    per_reply_cap = max(250, min(1200, (max_chars - 2000) // max(n * 2, 1)))
    blocks: list[str] = [header]
    for ep in session_eps:
        parts = [f"--- Turn {ep.turn_index} ---", f"User: {ep.query.strip()[:1200]}"]
        if ep.tool_outcomes:
            tool_snip = " | ".join(t.strip()[:220] for t in ep.tool_outcomes[:3])
            parts.append(f"Tools: {tool_snip[:500]}")
        if ep.assistant_reply.strip():
            parts.append(f"Assistant: {ep.assistant_reply.strip()[:per_reply_cap]}")
        blocks.append("\n".join(parts))
    full = "\n\n".join(blocks)
    if len(full) <= max_chars:
        return full
    # Preserve both opening context and late-session resolution/pushback.
    head_len = max_chars // 3
    tail_len = max_chars - head_len - 40
    return full[:head_len] + "\n\n[... middle turns trimmed ...]\n\n" + full[-tail_len:]


def distill_whole_sessions(
    episodes: list[TurnEpisode],
    llm_url: str,
    llm_model: str,
    llm_api_key: str = "not-needed",
    max_sessions: int = 0,
    workers: int = 6,
) -> tuple[list[MemoryCard], list[SFTExample]]:
    """Distills entire chronological sessions (1 call/session) to capture late-session nuances."""
    by_session: dict[str, list[TurnEpisode]] = {}
    session_order: list[str] = []
    for ep in episodes:
        if ep.session_id not in by_session:
            by_session[ep.session_id] = []
            session_order.append(ep.session_id)
        by_session[ep.session_id].append(ep)

    for sid in session_order:
        by_session[sid].sort(key=lambda e: e.turn_index)

    if max_sessions > 0:
        session_order = session_order[-max_sessions:]

    session_groups = [by_session[sid] for sid in session_order]

    def _process(sess_eps: list[TurnEpisode]) -> tuple[list[MemoryCard], list[SFTExample]]:
        sid = sess_eps[0].session_id
        src = sess_eps[0].source
        rendered = _render_session_transcript(sess_eps)
        messages = [
            {"role": "system", "content": SESSION_DISTILL_SYSTEM_PROMPT},
            {"role": "user", "content": rendered},
        ]
        raw = _call_chat_llm(llm_url, llm_model, llm_api_key, messages, temperature=0.35, timeout=240.0)
        parsed = _parse_json_object(raw)
        if not parsed:
            return [], []

        out_cards: list[MemoryCard] = []
        for entry in parsed.get("memories") or []:
            if not isinstance(entry, dict):
                continue
            try:
                imp = int(entry.get("importance", 0))
            except (TypeError, ValueError):
                imp = 0
            imp = max(0, min(3, imp))
            if imp == 0:
                continue
            hunch = str(entry.get("hunch") or "").strip()
            if _is_too_generic(hunch):
                continue
            domain = str(entry.get("domain") or "general").strip()[:40]
            target_n = min(8, IMPORTANCE_CUE_COUNTS[imp])
            cues: list[MemoryCue] = []
            seen_q: set[str] = set()
            for c in entry.get("cues") or []:
                if not isinstance(c, dict):
                    continue
                q = str(c.get("query") or "").strip()
                ctx = str(c.get("context") or "").strip()
                if len(q) < 6:
                    continue
                key = q.lower()
                if key in seen_q:
                    continue
                seen_q.add(key)
                cues.append(MemoryCue(context=ctx, query=q))
                if len(cues) >= target_n:
                    break
            if not cues:
                continue
            out_cards.append(
                MemoryCard(
                    card_id=_hash_id("sess", f"{sid}|{hunch}"),
                    source=f"session:{src}:{sid}",
                    domain=domain,
                    importance=imp,
                    hunch=hunch,
                    cues=cues,
                )
            )

        out_nones: list[SFTExample] = []
        for idx, rq in enumerate((parsed.get("routine_queries") or [])[:2]):
            q = str(rq or "").strip()
            if len(q) >= 8:
                out_nones.append(
                    SFTExample(
                        example_id=_hash_id("snat", f"{sid}:{idx}:{q}"),
                        card_id=_hash_id("scard", f"{sid}:{idx}"),
                        kind="natural_none",
                        context_turns=[],
                        query=q,
                        target="NONE",
                        source=f"session:{src}:{sid}",
                    )
                )
        return out_cards, out_nones

    all_cards: list[MemoryCard] = []
    all_nones: list[SFTExample] = []
    if workers > 1 and len(session_groups) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for c_list, n_list in pool.map(_process, session_groups):
                all_cards.extend(c_list)
                all_nones.extend(n_list)
    else:
        for grp in session_groups:
            c_list, n_list = _process(grp)
            all_cards.extend(c_list)
            all_nones.extend(n_list)
    return all_cards, all_nones


def distill_transcript_episodes(
    episodes: list[TurnEpisode],
    llm_url: str,
    llm_model: str,
    llm_api_key: str = "not-needed",
    workers: int = 6,
    max_context_turns: int = 2,
    max_context_chars: int = 1200,
) -> tuple[list[MemoryCard], list[SFTExample]]:
    """Extracts concrete memories + natural NONE examples from pre-cutoff transcript turns."""

    def _process(ep: TurnEpisode) -> tuple[MemoryCard | None, SFTExample | None]:
        ctx_text = render_context(
            ep.context_turns,
            max_turns=max_context_turns,
            max_chars=max_context_chars,
        )
        tools_excerpt = (
            "\n---\n".join(t[:600] for t in ep.tool_outcomes[:5])
            if ep.tool_outcomes
            else "(none)"
        )
        user_msg = (
            f"=== CUE ===\n"
            f"Recent context:\n{ctx_text}\n\n"
            f"User query (Q):\n{ep.query.strip()[:1200]}\n\n"
            f"=== ACTUAL OUTCOME ===\n"
            f"Assistant reply (A):\n{ep.assistant_reply.strip()[:2200] or '(none)'}\n\n"
            f"Tool outcomes (excerpt):\n{tools_excerpt}\n\n"
            f"User follow-up (R):\n{ep.user_followup.strip()[:1000] or '(end of session)'}\n"
        )
        messages = [
            {"role": "system", "content": TRANSCRIPT_DISTILL_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        raw = _call_chat_llm(llm_url, llm_model, llm_api_key, messages, temperature=0.35)
        parsed = _parse_json_object(raw)
        if not parsed:
            return None, None

        try:
            imp = int(parsed.get("importance", 0))
        except (TypeError, ValueError):
            imp = 0
        imp = max(0, min(3, imp))

        if imp == 0:
            q_clean = ep.query.strip()
            if len(q_clean) >= 8:
                natural_none = SFTExample(
                    example_id=_hash_id("natnone", f"{ep.session_id}:{ep.turn_index}:{q_clean}"),
                    card_id=_hash_id("natcard", f"{ep.session_id}:{ep.turn_index}"),
                    kind="natural_none",
                    context_turns=list(ep.context_turns[-max_context_turns:]),
                    query=q_clean,
                    target="NONE",
                    source=f"transcript:{ep.source}:{ep.session_id}",
                )
                return None, natural_none
            return None, None

        hunch = str(parsed.get("hunch") or "").strip()
        if _is_too_generic(hunch):
            return None, None

        domain = str(parsed.get("domain") or "general").strip()[:40]
        target_n = min(8, IMPORTANCE_CUE_COUNTS[imp])
        cues: list[MemoryCue] = []
        seen_q: set[str] = set()

        # Always include the real triggering query as cue #1 so real phrasing is grounded.
        real_q = ep.query.strip()
        if len(real_q) >= 6:
            seen_q.add(real_q.lower())
            real_ctx = "" if ctx_text == "(new session)" else ctx_text
            cues.append(MemoryCue(context=real_ctx, query=real_q))

        for c in parsed.get("cues") or []:
            if not isinstance(c, dict):
                continue
            q = str(c.get("query") or "").strip()
            ctx = str(c.get("context") or "").strip()
            if not q or len(q) < 6:
                continue
            key = q.lower()
            if key in seen_q:
                continue
            seen_q.add(key)
            cues.append(MemoryCue(context=ctx, query=q))
            if len(cues) >= target_n:
                break

        if not cues:
            return None, None

        card = MemoryCard(
            card_id=_hash_id("tr", f"{ep.session_id}:{ep.turn_index}|{hunch}"),
            source=f"transcript:{ep.source}:{ep.session_id}",
            domain=domain,
            importance=imp,
            hunch=hunch,
            cues=cues,
        )
        return card, None

    cards: list[MemoryCard] = []
    natural_nones: list[SFTExample] = []
    if workers > 1 and len(episodes) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_process, episodes))
    else:
        results = [_process(ep) for ep in episodes]

    for card, nat_none in results:
        if card is not None:
            cards.append(card)
        if nat_none is not None:
            natural_nones.append(nat_none)
    return cards, natural_nones


def generate_adversarial_nones(
    domains: list[str],
    target_count: int,
    llm_url: str,
    llm_model: str,
    llm_api_key: str = "not-needed",
    workers: int = 4,
    batch_size: int = 25,
) -> list[SFTExample]:
    if target_count <= 0:
        return []
    unique_domains = sorted({d.strip() for d in domains if d.strip()})[:40]
    domain_summary = ", ".join(unique_domains) if unique_domains else "software engineering, local AI, home automation, real estate, personal productivity"
    n_batches = max(1, (target_count + batch_size - 1) // batch_size)

    angles = [
        "unfamiliar open-source GitHub repos, CLI tools, and local installs not in the user's stack",
        "general coding, math, ML concepts, Python packages, and debugging questions with no personal history needed",
        "smart-home devices, Wi-Fi/router glitches, consumer gadgets, and one-off troubleshooting",
        "general real-estate questions, market trivia, gift ideas, travel, cooking, or everyday life questions",
        "brand-new AI models, benchmarks, scraping libraries, or cloud services the user hasn't configured before",
    ]

    def _gen_batch(batch_idx: int) -> list[SFTExample]:
        angle = angles[batch_idx % len(angles)]
        messages = [
            {"role": "system", "content": ADVERSARIAL_NONE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"User's general topic areas: {domain_summary}\n"
                    f"Focus angle for this batch: {angle}\n"
                    f"Generate {batch_size} diverse, messy, realistic queries where the sidecar MUST output NONE.\n"
                    f"Batch seed: {batch_idx + 1}\n"
                ),
            },
        ]
        raw = _call_chat_llm(llm_url, llm_model, llm_api_key, messages, temperature=0.8)
        parsed = _parse_json_object(raw)
        if not parsed:
            return []
        out: list[SFTExample] = []
        for idx, item in enumerate(parsed.get("nones") or []):
            if not isinstance(item, dict):
                continue
            q = str(item.get("query") or "").strip()
            ctx = str(item.get("context") or "").strip()
            if len(q) < 8:
                continue
            out.append(
                SFTExample(
                    example_id=_hash_id("advnone", f"{batch_idx}:{idx}:{q}"),
                    card_id=_hash_id("advcard", f"{batch_idx}:{idx}:{q}"),
                    kind="adversarial_none",
                    context_turns=_context_string_to_turns(ctx),
                    query=q,
                    target="NONE",
                    source=f"adversarial:{batch_idx}",
                )
            )
        return out

    all_nones: list[SFTExample] = []
    if workers > 1 and n_batches > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch in pool.map(_gen_batch, range(n_batches)):
                all_nones.extend(batch)
    else:
        for b in range(n_batches):
            all_nones.extend(_gen_batch(b))

    deduped: list[SFTExample] = []
    seen: set[str] = set()
    for ex in all_nones:
        key = ex.query.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(ex)
    return deduped[:target_count]


def build_sft_dataset(
    cards: list[MemoryCard],
    natural_nones: list[SFTExample],
    adversarial_nones: list[SFTExample],
    target_none_fraction: float = 0.22,
    val_fraction: float = 0.08,
    split_mode: str = "per_card_cue",
    max_val_positives: int = 600,
    exclude_none_pattern: str = "",
    balance_context: bool = True,
    seed: int = 42,
) -> tuple[list[SFTExample], list[SFTExample], dict]:
    """Expands memory cards + balanced NONEs into train/val SFT splits.

    split_mode='per_card_cue' holds out 1 unseen cue from multi-cue cards so validation tracks
    recall generalization to new phrasings of trained memories (rather than unseen-card perplexity).
    balance_context=True matches the has_context rate of NONEs to positive memories so presence of
    prior turns cannot act as a shortcut for predicting NONE.
    """
    rng = random.Random(seed)
    positives: list[SFTExample] = []
    seen_pos: set[tuple[str, str]] = set()
    for card in cards:
        kind = "doc_memory" if card.source.startswith("doc:") else "transcript_memory"
        for idx, cue in enumerate(card.cues):
            dedupe_key = (cue.query.lower(), card.hunch.lower())
            if dedupe_key in seen_pos:
                continue
            seen_pos.add(dedupe_key)
            positives.append(
                SFTExample(
                    example_id=_hash_id("pos", f"{card.card_id}:{idx}:{cue.query}"),
                    card_id=card.card_id,
                    kind=kind,
                    context_turns=_context_string_to_turns(cue.context),
                    query=cue.query,
                    target=card.hunch,
                    source=card.source,
                )
            )

    excl_re = re.compile(exclude_none_pattern, re.IGNORECASE) if exclude_none_pattern else None

    def _keep_none(ex: SFTExample) -> bool:
        if excl_re is None:
            return True
        if excl_re.search(ex.query):
            return False
        for t in ex.context_turns:
            if excl_re.search(t.content):
                return False
        return True

    nat_pool = [ex for ex in natural_nones if _keep_none(ex)]
    adv_pool = [ex for ex in adversarial_nones if _keep_none(ex)]
    rng.shuffle(nat_pool)
    rng.shuffle(adv_pool)

    n_pos = len(positives)
    desired_nones = int(round(n_pos * target_none_fraction / max(1.0 - target_none_fraction, 0.05)))

    half = desired_nones // 2
    picked_nat = nat_pool[:half]
    picked_adv = adv_pool[: desired_nones - len(picked_nat)]
    remaining = desired_nones - (len(picked_nat) + len(picked_adv))
    if remaining > 0:
        if len(nat_pool) > len(picked_nat):
            picked_nat.extend(nat_pool[len(picked_nat) : len(picked_nat) + remaining])
        elif len(adv_pool) > len(picked_adv):
            picked_adv.extend(adv_pool[len(picked_adv) : len(picked_adv) + remaining])

    nones = list(picked_nat) + list(picked_adv)

    if balance_context and positives and nones:
        pos_ctx_frac = sum(1 for x in positives if x.context_turns) / len(positives)
        max_none_ctx = int(round(len(nones) * pos_ctx_frac))
        ctx_indices = [i for i, x in enumerate(nones) if x.context_turns]
        if len(ctx_indices) > max_none_ctx:
            rng.shuffle(ctx_indices)
            for drop_i in ctx_indices[max_none_ctx:]:
                ex = nones[drop_i]
                nones[drop_i] = SFTExample(
                    example_id=ex.example_id,
                    card_id=ex.card_id,
                    kind=ex.kind,
                    context_turns=[],
                    query=ex.query,
                    target=ex.target,
                    source=ex.source,
                )

    pos_groups: dict[str, list[SFTExample]] = {}
    for ex in positives:
        pos_groups.setdefault(ex.card_id, []).append(ex)

    train_pos: list[SFTExample] = []
    val_pos: list[SFTExample] = []

    if split_mode == "per_card_cue":
        multi_cards = [cid for cid, grp in pos_groups.items() if len(grp) >= 2]
        rng.shuffle(multi_cards)
        val_cap = max_val_positives if max_val_positives > 0 else len(multi_cards)
        val_selected_cards = set(multi_cards[:val_cap])
        for cid, grp in pos_groups.items():
            shuffled = list(grp)
            rng.shuffle(shuffled)
            if cid in val_selected_cards:
                val_pos.append(shuffled[0])
                train_pos.extend(shuffled[1:])
            else:
                train_pos.extend(shuffled)
    else:
        pos_card_ids = list(pos_groups.keys())
        rng.shuffle(pos_card_ids)
        n_val_pos_cards = max(1, int(round(len(pos_card_ids) * val_fraction))) if len(pos_card_ids) > 1 else 0
        val_pos_ids = set(pos_card_ids[:n_val_pos_cards])
        for cid, grp in pos_groups.items():
            if cid in val_pos_ids:
                val_pos.extend(grp)
            else:
                train_pos.extend(grp)

    rng.shuffle(nones)
    desired_val_nones = int(round(len(val_pos) * target_none_fraction / max(1.0 - target_none_fraction, 0.05)))
    n_val_nones = min(len(nones) // 2, desired_val_nones) if nones else 0

    val_examples = list(val_pos) + list(nones[:n_val_nones])
    train_examples = list(train_pos) + list(nones[n_val_nones:])
    rng.shuffle(train_examples)
    rng.shuffle(val_examples)

    tr_pos = [x for x in train_examples if x.target != "NONE"]
    tr_none = [x for x in train_examples if x.target == "NONE"]
    stats = {
        "memory_cards": len(cards),
        "positive_examples": len(positives),
        "natural_nones_used": len(picked_nat),
        "adversarial_nones_used": len(picked_adv),
        "train_total": len(train_examples),
        "val_total": len(val_examples),
        "split_mode": split_mode,
        "train_none_fraction": round(len(tr_none) / max(len(train_examples), 1), 3),
        "val_none_fraction": round(
            sum(1 for x in val_examples if x.target == "NONE") / max(len(val_examples), 1),
            3,
        ),
        "train_pos_ctx_fraction": round(
            sum(1 for x in tr_pos if x.context_turns) / max(len(tr_pos), 1), 3
        ),
        "train_none_ctx_fraction": round(
            sum(1 for x in tr_none if x.context_turns) / max(len(tr_none), 1), 3
        ),
    }
    return train_examples, val_examples, stats


def write_jsonl(items: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")


def read_sft_examples(path: Path) -> list[SFTExample]:
    rows: list[SFTExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(SFTExample.from_dict(json.loads(line)))
    return rows


def read_memory_cards(path: Path) -> list[MemoryCard]:
    rows: list[MemoryCard] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(MemoryCard.from_dict(json.loads(line)))
    return rows
