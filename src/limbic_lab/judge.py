from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from limbic_lab.prompts import build_judge_messages
from limbic_lab.schema import JudgeVerdict, TurnEpisode

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_judge_json(raw: str) -> JudgeVerdict:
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
        data = json.loads(text)
    except json.JSONDecodeError:
        return JudgeVerdict(
            action="skip",
            reason="judge_parse_error",
            raw_response=raw,
        )

    action = str(data.get("action", "skip")).strip().lower()
    if action not in {"skip", "ranked", "grounded_fallback"}:
        action = "skip"

    chosen = str(data.get("chosen", "")).strip()
    rejected = str(data.get("rejected", "")).strip()
    reason = str(data.get("reason", "")).strip()

    if action != "skip" and (not chosen or not rejected or chosen == rejected):
        return JudgeVerdict(
            action="skip",
            reason=f"invalid_pair:{reason}",
            raw_response=raw,
        )

    return JudgeVerdict(
        action=action,  # type: ignore[arg-type]
        chosen=chosen,
        rejected=rejected,
        reason=reason,
        raw_response=raw,
    )


@dataclass
class OpenAIJudgeClient:
    base_url: str
    model: str
    api_key: str = "not-needed"
    timeout_seconds: float = 120.0
    temperature: float = 0.0

    def evaluate(
        self,
        episode: TurnEpisode,
        live_hunch: str,
        candidate_hunches: list[str],
        max_context_turns: int = 2,
        max_context_chars: int = 1200,
    ) -> JudgeVerdict:
        messages = build_judge_messages(
            episode=episode,
            live_hunch=live_hunch,
            candidate_hunches=candidate_hunches,
            max_context_turns=max_context_turns,
            max_context_chars=max_context_chars,
        )
        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()

        choices = body.get("choices") or []
        content = ""
        if choices:
            content = str(choices[0].get("message", {}).get("content") or "")
        return parse_judge_json(content)
