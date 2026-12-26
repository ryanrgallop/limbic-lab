from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from limbic_lab.schema import ContextTurn, TurnEpisode

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)


def clean_user_input(raw: str) -> str:
    match = _USER_REQUEST_RE.search(raw)
    text = match.group(1) if match else raw
    return text.strip()


def _epoch_ms_to_iso(at_ms: int | float | None) -> str:
    if at_ms is None:
        return ""
    try:
        return datetime.fromtimestamp(float(at_ms) / 1000.0, tz=timezone.utc).isoformat()
    except (OSError, OverflowError, ValueError):
        return ""


def _parse_iso_ts(raw: str) -> float:
    if not raw:
        return 0.0
    try:
        normalized = raw.replace("Z", "+00:00")
        return datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        return 0.0


def _session_sort_key(episodes: list[TurnEpisode]) -> float:
    for ep in episodes:
        ts = _parse_iso_ts(ep.created_at)
        if ts > 0:
            return ts
    return 0.0


def _parse_antigravity_file(
    path: Path,
    session_id: str,
    drop_empty_assistant: bool = True,
) -> list[TurnEpisode]:
    events: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    turn_buckets: list[dict] = []
    current: dict | None = None

    for ev in events:
        ev_type = ev.get("type")
        if ev_type == "USER_INPUT":
            text = clean_user_input(str(ev.get("content", "")))
            if not text:
                continue
            if current is not None:
                turn_buckets.append(current)
            current = {
                "query": text,
                "created_at": str(ev.get("created_at", "")),
                "assistant_parts": [],
                "tool_outcomes": [],
            }
        elif current is not None:
            if ev_type == "PLANNER_RESPONSE":
                content = str(ev.get("content", "")).strip()
                if content:
                    current["assistant_parts"].append(content)
            elif ev_type == "GENERIC":
                content = str(ev.get("content", "")).strip()
                exit_code = ev.get("exit_code")
                if content:
                    prefix = f"[exit={exit_code}] " if exit_code is not None else ""
                    current["tool_outcomes"].append(prefix + content)

    if current is not None:
        turn_buckets.append(current)

    episodes: list[TurnEpisode] = []
    history: list[ContextTurn] = []
    for idx, bucket in enumerate(turn_buckets):
        assistant_reply = "\n\n".join(bucket["assistant_parts"]).strip()
        followup = turn_buckets[idx + 1]["query"] if idx + 1 < len(turn_buckets) else ""
        keep = bool(assistant_reply) if drop_empty_assistant else bool(assistant_reply or bucket["tool_outcomes"] or followup)
        if keep:
            episodes.append(
                TurnEpisode(
                    session_id=session_id,
                    turn_index=idx,
                    created_at=bucket["created_at"],
                    source="antigravity",
                    context_turns=list(history),
                    query=bucket["query"],
                    assistant_reply=assistant_reply,
                    tool_outcomes=list(bucket["tool_outcomes"]),
                    user_followup=followup,
                )
            )
        history.append(ContextTurn(role="user", content=bucket["query"]))
        if assistant_reply:
            history.append(ContextTurn(role="assistant", content=assistant_reply))

    return episodes


def extract_antigravity_sessions(
    brain_dir: Path,
    min_user_turns: int = 2,
    max_sessions: int | None = None,
    drop_empty_assistant: bool = True,
) -> list[list[TurnEpisode]]:
    candidates = sorted(
        brain_dir.glob("*/.system_generated/logs/transcript.jsonl"),
        key=lambda p: p.stat().st_mtime,
    )
    sessions: list[list[TurnEpisode]] = []
    for path in candidates:
        session_id = path.parent.parent.parent.name
        episodes = _parse_antigravity_file(
            path,
            session_id=session_id,
            drop_empty_assistant=drop_empty_assistant,
        )
        if len(episodes) >= min_user_turns:
            sessions.append(episodes)

    sessions.sort(key=_session_sort_key)
    if max_sessions is not None and max_sessions > 0:
        sessions = sessions[-max_sessions:]
    return sessions


def _format_omb_activity(text: str | None, payload: dict) -> str:
    tool = payload.get("tool")
    if isinstance(tool, dict):
        name = str(tool.get("name") or tool.get("tool") or "tool")
        ok = tool.get("ok")
        status = f"ok={ok}" if ok is not None else "activity"
        detail = str(
            tool.get("summary")
            or tool.get("output")
            or tool.get("error")
            or text
            or ""
        ).strip()
        return f"[{name} {status}] {detail}".strip()
    return str(text or "").strip()


def _extract_omb_user_text(text: str | None, payload: dict) -> str:
    parts: list[str] = []
    body = str(text or payload.get("text") or "").strip()
    if body:
        parts.append(body)
    for att in payload.get("attachments") or []:
        if isinstance(att, dict) and att.get("kind") == "audio":
            transcript = str(att.get("text") or "").strip()
            if transcript:
                parts.append(transcript)
    return "\n".join(parts).strip()


def extract_omb_sqlite_sessions(
    db_path: Path,
    min_user_turns: int = 2,
    max_sessions: int | None = None,
    drop_empty_assistant: bool = True,
) -> list[list[TurnEpisode]]:
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT thread_id, at, role, kind, text, json FROM messages ORDER BY thread_id, at ASC"
        ).fetchall()
    finally:
        conn.close()

    by_thread: dict[str, list[tuple]] = {}
    for row in rows:
        by_thread.setdefault(str(row[0]), []).append(row)

    sessions: list[list[TurnEpisode]] = []
    for thread_id, thread_rows in by_thread.items():
        # Split threads on explicit "Start fresh" compaction dividers so context resets cleanly.
        segments: list[list[dict]] = [[]]
        current: dict | None = None

        for _, at_ms, role, kind, text, raw_json in thread_rows:
            try:
                payload = json.loads(raw_json) if raw_json else {}
            except json.JSONDecodeError:
                payload = {}

            if kind == "compaction" and isinstance(payload.get("compaction"), dict):
                if payload["compaction"].get("fresh") is True:
                    if current is not None:
                        segments[-1].append(current)
                        current = None
                    if segments[-1]:
                        segments.append([])
                    continue

            if role == "user" and kind == "text":
                if payload.get("peerAsk") is not None or payload.get("unattended") is True:
                    continue
                user_text = _extract_omb_user_text(text, payload)
                if not user_text:
                    continue
                if current is not None:
                    segments[-1].append(current)
                current = {
                    "query": user_text,
                    "created_at": _epoch_ms_to_iso(at_ms),
                    "assistant_parts": [],
                    "tool_outcomes": [],
                }
            elif current is not None:
                if role == "bot" and kind == "text":
                    body = str(text or payload.get("text") or "").strip()
                    if body:
                        current["assistant_parts"].append(body)
                elif kind == "activity":
                    act = _format_omb_activity(text, payload)
                    if act:
                        current["tool_outcomes"].append(act)

        if current is not None:
            segments[-1].append(current)

        for seg_idx, buckets in enumerate(segments):
            if len(buckets) < min_user_turns:
                continue
            seg_id = f"omb:{thread_id}" if len(segments) == 1 else f"omb:{thread_id}#{seg_idx}"
            episodes: list[TurnEpisode] = []
            history: list[ContextTurn] = []
            for idx, bucket in enumerate(buckets):
                assistant_reply = "\n\n".join(bucket["assistant_parts"]).strip()
                followup = buckets[idx + 1]["query"] if idx + 1 < len(buckets) else ""
                keep = bool(assistant_reply) if drop_empty_assistant else bool(assistant_reply or bucket["tool_outcomes"] or followup)
                if keep:
                    episodes.append(
                        TurnEpisode(
                            session_id=seg_id,
                            turn_index=idx,
                            created_at=bucket["created_at"],
                            source="omb",
                            context_turns=list(history),
                            query=bucket["query"],
                            assistant_reply=assistant_reply,
                            tool_outcomes=list(bucket["tool_outcomes"]),
                            user_followup=followup,
                        )
                    )
                history.append(ContextTurn(role="user", content=bucket["query"]))
                if assistant_reply:
                    history.append(ContextTurn(role="assistant", content=assistant_reply))
            if len(episodes) >= min_user_turns:
                sessions.append(episodes)

    sessions.sort(key=_session_sort_key)
    if max_sessions is not None and max_sessions > 0:
        sessions = sessions[-max_sessions:]
    return sessions


def _extract_claude_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                txt = str(item.get("text", "")).strip()
                if txt:
                    parts.append(txt)
        return "\n\n".join(parts).strip()
    return ""


def _parse_claude_code_file(
    path: Path,
    drop_empty_assistant: bool = True,
) -> list[TurnEpisode]:
    turn_buckets: list[dict] = []
    current: dict | None = None
    session_id = f"claude:{path.stem}"

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            if ev.get("isSidechain") or ev.get("isMeta"):
                continue
            if ev.get("sessionId"):
                session_id = f"claude:{ev['sessionId']}"

            ev_type = ev.get("type")
            msg = ev.get("message")
            if not isinstance(msg, dict):
                continue

            if ev_type == "user":
                text = _extract_claude_text(msg.get("content"))
                if not text:
                    continue
                if current is not None:
                    turn_buckets.append(current)
                current = {
                    "query": text,
                    "created_at": str(ev.get("timestamp", "")),
                    "assistant_parts": [],
                    "tool_outcomes": [],
                }
            elif ev_type == "assistant" and current is not None:
                text = _extract_claude_text(msg.get("content"))
                if text:
                    current["assistant_parts"].append(text)

    if current is not None:
        turn_buckets.append(current)

    episodes: list[TurnEpisode] = []
    history: list[ContextTurn] = []
    for idx, bucket in enumerate(turn_buckets):
        assistant_reply = "\n\n".join(bucket["assistant_parts"]).strip()
        followup = turn_buckets[idx + 1]["query"] if idx + 1 < len(turn_buckets) else ""
        keep = bool(assistant_reply) if drop_empty_assistant else bool(assistant_reply or followup)
        if keep:
            episodes.append(
                TurnEpisode(
                    session_id=session_id,
                    turn_index=idx,
                    created_at=bucket["created_at"],
                    source="claude_code",
                    context_turns=list(history),
                    query=bucket["query"],
                    assistant_reply=assistant_reply,
                    tool_outcomes=[],
                    user_followup=followup,
                )
            )
        history.append(ContextTurn(role="user", content=bucket["query"]))
        if assistant_reply:
            history.append(ContextTurn(role="assistant", content=assistant_reply))

    return episodes


def extract_claude_code_sessions(
    projects_dir: Path,
    min_user_turns: int = 2,
    max_sessions: int | None = None,
    drop_empty_assistant: bool = True,
    before_iso: str = "",
) -> list[list[TurnEpisode]]:
    cutoff_ts = _parse_iso_ts(before_iso) if before_iso else 0.0
    candidates = sorted(
        projects_dir.glob("*/*.jsonl"),
        key=lambda p: p.stat().st_mtime,
    )
    sessions: list[list[TurnEpisode]] = []
    for path in candidates:
        episodes = _parse_claude_code_file(path, drop_empty_assistant=drop_empty_assistant)
        if len(episodes) < min_user_turns:
            continue
        if cutoff_ts > 0.0:
            last_ts = max((_parse_iso_ts(e.created_at) for e in episodes), default=0.0)
            if last_ts >= cutoff_ts:
                continue
        sessions.append(episodes)

    sessions.sort(key=_session_sort_key)
    if max_sessions is not None and max_sessions > 0:
        sessions = sessions[-max_sessions:]
    return sessions


def extract_generic_jsonl(
    input_path: Path,
    min_user_turns: int = 2,
    max_sessions: int | None = None,
) -> list[list[TurnEpisode]]:
    sessions: list[list[TurnEpisode]] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            session_id = str(raw.get("session_id", f"generic-{line_no}"))
            source = str(raw.get("source", "generic"))
            messages = raw.get("messages", [])
            buckets: list[dict] = []
            current: dict | None = None
            for msg in messages:
                role = msg.get("role")
                content = str(msg.get("content", "")).strip()
                if not content:
                    continue
                if role == "user":
                    if current is not None:
                        buckets.append(current)
                    current = {
                        "query": content,
                        "created_at": str(msg.get("created_at", raw.get("created_at", ""))),
                        "assistant_parts": [],
                        "tool_outcomes": [],
                    }
                elif current is not None:
                    if role == "assistant":
                        current["assistant_parts"].append(content)
                    elif role == "tool":
                        current["tool_outcomes"].append(content)
            if current is not None:
                buckets.append(current)

            episodes: list[TurnEpisode] = []
            history: list[ContextTurn] = []
            for idx, bucket in enumerate(buckets):
                assistant_reply = "\n\n".join(bucket["assistant_parts"]).strip()
                followup = buckets[idx + 1]["query"] if idx + 1 < len(buckets) else ""
                episodes.append(
                    TurnEpisode(
                        session_id=session_id,
                        turn_index=idx,
                        created_at=bucket["created_at"],
                        source=source,
                        context_turns=list(history),
                        query=bucket["query"],
                        assistant_reply=assistant_reply,
                        tool_outcomes=list(bucket["tool_outcomes"]),
                        user_followup=followup,
                    )
                )
                history.append(ContextTurn(role="user", content=bucket["query"]))
                if assistant_reply:
                    history.append(ContextTurn(role="assistant", content=assistant_reply))

            if len(episodes) >= min_user_turns:
                sessions.append(episodes)

    sessions.sort(key=_session_sort_key)
    if max_sessions is not None and max_sessions > 0:
        sessions = sessions[-max_sessions:]
    return sessions


def merge_sessions_chronologically(
    *session_groups: list[list[TurnEpisode]],
    max_sessions: int | None = None,
) -> list[list[TurnEpisode]]:
    combined: list[list[TurnEpisode]] = []
    for group in session_groups:
        combined.extend(group)
    combined.sort(key=_session_sort_key)
    if max_sessions is not None and max_sessions > 0:
        combined = combined[-max_sessions:]
    return combined


def split_sessions_chronologically(
    sessions: list[list[TurnEpisode]],
    eval_fraction: float = 0.2,
) -> tuple[list[TurnEpisode], list[TurnEpisode]]:
    if not sessions:
        return [], []
    if len(sessions) == 1:
        return list(sessions[0]), []

    eval_count = max(1, int(round(len(sessions) * eval_fraction)))
    eval_count = min(eval_count, len(sessions) - 1)
    train_sessions = sessions[:-eval_count]
    eval_sessions = sessions[-eval_count:]

    train_episodes = [ep for sess in train_sessions for ep in sess]
    eval_episodes = [ep for sess in eval_sessions for ep in sess]
    return train_episodes, eval_episodes


def write_episodes_jsonl(episodes: list[TurnEpisode], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")


def read_episodes_jsonl(path: Path) -> list[TurnEpisode]:
    episodes: list[TurnEpisode] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                episodes.append(TurnEpisode.from_dict(json.loads(line)))
    return episodes
