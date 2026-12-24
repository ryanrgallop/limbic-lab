from __future__ import annotations

import json
import re
from pathlib import Path

from limbic_lab.schema import ContextTurn, TurnEpisode

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)


def clean_user_input(raw: str) -> str:
    match = _USER_REQUEST_RE.search(raw)
    text = match.group(1) if match else raw
    return text.strip()


def _parse_antigravity_file(path: Path, session_id: str) -> list[TurnEpisode]:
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
        if assistant_reply or bucket["tool_outcomes"] or followup:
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
) -> list[list[TurnEpisode]]:
    candidates = sorted(
        brain_dir.glob("*/.system_generated/logs/transcript.jsonl"),
        key=lambda p: p.stat().st_mtime,
    )
    sessions: list[list[TurnEpisode]] = []
    for path in candidates:
        session_id = path.parent.parent.parent.name
        episodes = _parse_antigravity_file(path, session_id=session_id)
        if len(episodes) >= min_user_turns:
            sessions.append(episodes)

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

    if max_sessions is not None and max_sessions > 0:
        sessions = sessions[-max_sessions:]
    return sessions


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
