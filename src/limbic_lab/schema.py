from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


def default_data_dir() -> Path:
    return Path.home() / ".local" / "share" / "limbic-lab"


@dataclass
class ContextTurn:
    role: Literal["user", "assistant"]
    content: str


@dataclass
class TurnEpisode:
    session_id: str
    turn_index: int
    created_at: str
    source: str
    context_turns: list[ContextTurn]
    query: str
    assistant_reply: str
    tool_outcomes: list[str] = field(default_factory=list)
    user_followup: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> TurnEpisode:
        turns = [ContextTurn(**t) for t in raw.get("context_turns", [])]
        return cls(
            session_id=raw["session_id"],
            turn_index=int(raw["turn_index"]),
            created_at=raw.get("created_at", ""),
            source=raw.get("source", "unknown"),
            context_turns=turns,
            query=raw["query"],
            assistant_reply=raw.get("assistant_reply", ""),
            tool_outcomes=list(raw.get("tool_outcomes", [])),
            user_followup=raw.get("user_followup", ""),
        )


@dataclass
class JudgeVerdict:
    action: Literal["skip", "ranked", "grounded_fallback", "silence"]
    chosen: str = ""
    rejected: str = ""
    reason: str = ""
    raw_response: str = ""


@dataclass
class PreferencePair:
    pair_id: str
    session_id: str
    turn_index: int
    created_at: str
    prompt: str
    chosen: str
    rejected: str
    source: Literal["ranked", "grounded_fallback", "silence"]
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> PreferencePair:
        return cls(
            pair_id=raw["pair_id"],
            session_id=raw["session_id"],
            turn_index=int(raw["turn_index"]),
            created_at=raw.get("created_at", ""),
            prompt=raw["prompt"],
            chosen=raw["chosen"],
            rejected=raw["rejected"],
            source=raw["source"],
            reason=raw.get("reason", ""),
        )
