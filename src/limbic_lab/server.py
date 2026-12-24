from __future__ import annotations

import queue
import random
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from limbic_lab.judge import OpenAIJudgeClient
from limbic_lab.schema import ContextTurn, PreferencePair, TurnEpisode
from limbic_lab.sidecar import SidecarModel
from limbic_lab.train import ReplayBuffer, sample_replay_batch


class TurnMsg(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HunchRequest(BaseModel):
    session_id: str = "live"
    context_turns: list[TurnMsg] = Field(default_factory=list)
    query: str
    max_tokens: int = 96
    temperature: float = 0.2


class HunchResponse(BaseModel):
    hunch: str
    prompt: str


class ObserveRequest(BaseModel):
    session_id: str = "live"
    turn_index: int = 0
    context_turns: list[TurnMsg] = Field(default_factory=list)
    query: str
    live_hunch: str
    assistant_reply: str = ""
    tool_outcomes: list[str] = Field(default_factory=list)
    user_followup: str = ""


def create_app(
    sidecar: SidecarModel,
    judge: OpenAIJudgeClient | None,
    data_dir: Path,
    candidate_count: int = 3,
    max_hunch_tokens: int = 96,
    update_every: int = 2,
) -> FastAPI:
    app = FastAPI(title="limbic-lab sidecar")
    replay_buffer = ReplayBuffer(data_dir / "live_replay_buffer.jsonl")
    observe_queue: queue.Queue[ObserveRequest] = queue.Queue()
    pending_new: list[PreferencePair] = []
    rng = random.Random()
    stats = {
        "hunch_calls": 0,
        "observe_queued": 0,
        "skipped": 0,
        "silence": 0,
        "ranked": 0,
        "grounded_fallback": 0,
        "updates": 0,
        "last_error": "",
    }

    def worker() -> None:
        while True:
            req = observe_queue.get()
            try:
                if judge is None:
                    stats["skipped"] += 1
                    continue
                ctx = [ContextTurn(role=t.role, content=t.content) for t in req.context_turns]
                ep = TurnEpisode(
                    session_id=req.session_id,
                    turn_index=req.turn_index,
                    created_at=datetime.now(timezone.utc).isoformat(),
                    source="live",
                    context_turns=ctx,
                    query=req.query,
                    assistant_reply=req.assistant_reply,
                    tool_outcomes=req.tool_outcomes,
                    user_followup=req.user_followup,
                )
                prompt = sidecar.format_prompt(ctx, req.query)
                candidates = sidecar.sample_candidates(
                    prompt,
                    count=candidate_count,
                    max_tokens=max_hunch_tokens,
                )
                verdict = judge.evaluate(
                    episode=ep,
                    live_hunch=req.live_hunch,
                    candidate_hunches=candidates,
                    max_context_turns=sidecar.max_context_turns,
                    max_context_chars=sidecar.max_context_chars,
                )
                if verdict.action == "skip":
                    stats["skipped"] += 1
                    continue
                stats[verdict.action] += 1
                pair = PreferencePair(
                    pair_id=uuid.uuid4().hex[:12],
                    session_id=req.session_id,
                    turn_index=req.turn_index,
                    created_at=ep.created_at,
                    prompt=prompt,
                    chosen=verdict.chosen,
                    rejected=verdict.rejected,
                    source=verdict.action,
                    reason=verdict.reason,
                )
                replay_buffer.append(pair)
                pending_new.append(pair)
                if len(pending_new) >= update_every:
                    batch = sample_replay_batch(
                        new_pairs=pending_new,
                        replay_buffer=replay_buffer.pairs,
                        batch_size=sidecar.train_cfg.batch_size,
                        replay_ratio=sidecar.train_cfg.replay_ratio,
                        rng=rng,
                    )
                    sidecar.update_batch(batch)
                    stats["updates"] += 1
                    pending_new.clear()
            except Exception as exc:
                stats["last_error"] = repr(exc)
            finally:
                observe_queue.task_done()

    threading.Thread(target=worker, daemon=True).start()

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model": sidecar.model_id,
            "prompt_mode": sidecar.prompt_mode,
            "judge_enabled": judge is not None,
        }

    @app.get("/stats")
    def get_stats() -> dict:
        return {
            **stats,
            "replay_buffer_size": len(replay_buffer.pairs),
            "queue_depth": observe_queue.qsize(),
        }

    @app.post("/hunch", response_model=HunchResponse)
    def hunch(req: HunchRequest) -> HunchResponse:
        ctx = [ContextTurn(role=t.role, content=t.content) for t in req.context_turns]
        prompt = sidecar.format_prompt(ctx, req.query)
        text = sidecar.generate_hunch(
            prompt=prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
        stats["hunch_calls"] += 1
        return HunchResponse(hunch=text, prompt=prompt)

    @app.post("/observe")
    def observe(req: ObserveRequest) -> dict:
        observe_queue.put(req)
        stats["observe_queued"] += 1
        return {"queued": True, "queue_depth": observe_queue.qsize()}

    return app
