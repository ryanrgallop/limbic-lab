from __future__ import annotations

import json
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from limbic_lab.extract import read_episodes_jsonl
from limbic_lab.judge import OpenAIJudgeClient
from limbic_lab.schema import PreferencePair, TurnEpisode
from limbic_lab.sidecar import SidecarModel
from limbic_lab.train import ReplayBuffer, sample_replay_batch


def run_offline_replay(
    sidecar: SidecarModel,
    judge: OpenAIJudgeClient,
    train_episodes: list[TurnEpisode],
    eval_episodes: list[TurnEpisode],
    run_dir: Path,
    candidate_count: int = 3,
    max_hunch_tokens: int = 96,
    update_every: int = 2,
    seed: int = 42,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    replay_buffer = ReplayBuffer(run_dir / "replay_buffer.jsonl")
    events_path = run_dir / "replay_events.jsonl"
    rng = random.Random(seed)

    stats = {
        "train_turns": len(train_episodes),
        "eval_turns": len(eval_episodes),
        "skipped": 0,
        "judge_parse_errors": 0,
        "ranked": 0,
        "grounded_fallback": 0,
        "updates": 0,
        "hunch_latency_s_avg": 0.0,
        "update_latency_s_avg": 0.0,
        "eval_changed_hunches": 0,
        "eval_unique_trained_hunches": 0,
    }
    hunch_latencies: list[float] = []
    update_latencies: list[float] = []
    pending_new: list[PreferencePair] = []

    with events_path.open("w", encoding="utf-8") as log_fh:
        for idx, ep in enumerate(train_episodes):
            prompt = sidecar.format_prompt(ep.context_turns, ep.query)
            t0 = time.perf_counter()
            live_hunch = sidecar.generate_hunch(prompt, max_tokens=max_hunch_tokens)
            hunch_latencies.append(time.perf_counter() - t0)
            candidates = sidecar.sample_candidates(
                prompt,
                count=candidate_count,
                max_tokens=max_hunch_tokens,
            )
            verdict = judge.evaluate(
                episode=ep,
                live_hunch=live_hunch,
                candidate_hunches=candidates,
                max_context_turns=sidecar.max_context_turns,
            )

            event = {
                "step": idx,
                "session_id": ep.session_id,
                "turn_index": ep.turn_index,
                "live_hunch": live_hunch,
                "candidates": candidates,
                "action": verdict.action,
                "reason": verdict.reason,
                "chosen": verdict.chosen,
                "rejected": verdict.rejected,
            }

            if verdict.action == "skip":
                stats["skipped"] += 1
                if verdict.reason == "judge_parse_error":
                    stats["judge_parse_errors"] += 1
            else:
                stats[verdict.action] += 1
                pair = PreferencePair(
                    pair_id=uuid.uuid4().hex[:12],
                    session_id=ep.session_id,
                    turn_index=ep.turn_index,
                    created_at=ep.created_at or datetime.now(timezone.utc).isoformat(),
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
                    u0 = time.perf_counter()
                    metrics = sidecar.update_batch(batch)
                    update_latencies.append(time.perf_counter() - u0)
                    stats["updates"] += 1
                    event["train_metrics"] = metrics
                    pending_new.clear()

            log_fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            log_fh.flush()
            if (idx + 1) % 5 == 0 or idx + 1 == len(train_episodes):
                print(
                    f"[train {idx + 1}/{len(train_episodes)}] "
                    f"skip={stats['skipped']} rank={stats['ranked']} "
                    f"fallback={stats['grounded_fallback']} updates={stats['updates']}",
                    flush=True,
                )

        if pending_new:
            batch = sample_replay_batch(
                new_pairs=pending_new,
                replay_buffer=replay_buffer.pairs,
                batch_size=sidecar.train_cfg.batch_size,
                replay_ratio=sidecar.train_cfg.replay_ratio,
                rng=rng,
            )
            u0 = time.perf_counter()
            sidecar.update_batch(batch)
            update_latencies.append(time.perf_counter() - u0)
            stats["updates"] += 1

    eval_rows: list[dict] = []
    for ep in eval_episodes:
        prompt = sidecar.format_prompt(ep.context_turns, ep.query)
        base_hunch = sidecar.generate_hunch(
            prompt,
            max_tokens=max_hunch_tokens,
            temperature=0.0,
            use_base_only=True,
        )
        trained_hunch = sidecar.generate_hunch(
            prompt,
            max_tokens=max_hunch_tokens,
            temperature=0.0,
            use_base_only=False,
        )
        eval_rows.append(
            {
                "session_id": ep.session_id,
                "turn_index": ep.turn_index,
                "query": ep.query,
                "base_hunch": base_hunch,
                "trained_hunch": trained_hunch,
                "actual_followup": ep.user_followup,
            }
        )

    stats["hunch_latency_s_avg"] = (
        round(sum(hunch_latencies) / len(hunch_latencies), 3) if hunch_latencies else 0.0
    )
    stats["update_latency_s_avg"] = (
        round(sum(update_latencies) / len(update_latencies), 3) if update_latencies else 0.0
    )
    stats["eval_changed_hunches"] = sum(
        1 for r in eval_rows if r["base_hunch"] != r["trained_hunch"]
    )
    stats["eval_unique_trained_hunches"] = len({r["trained_hunch"] for r in eval_rows if r["trained_hunch"]})

    (run_dir / "eval_comparison.json").write_text(
        json.dumps({"stats": stats, "eval": eval_rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(run_dir / "eval_report.md", stats, eval_rows)
    return stats


def _write_markdown_report(path: Path, stats: dict, eval_rows: list[dict]) -> None:
    lines = [
        "# Sidecar Offline Replay Eval",
        "",
        f"- Train turns: {stats['train_turns']}",
        f"- Eval turns: {stats['eval_turns']}",
        f"- Gate skipped: {stats['skipped']} (parse errors: {stats.get('judge_parse_errors', 0)})",
        f"- Sample ranked: {stats['ranked']}",
        f"- Grounded fallback: {stats['grounded_fallback']}",
        f"- LoRA micro-updates: {stats['updates']}",
        f"- Avg hunch latency: {stats.get('hunch_latency_s_avg', 0.0)}s",
        f"- Avg LoRA update latency: {stats.get('update_latency_s_avg', 0.0)}s",
        f"- Eval hunches changed vs. base: {stats.get('eval_changed_hunches', 0)}/{stats['eval_turns']}",
        f"- Unique trained eval hunches: {stats.get('eval_unique_trained_hunches', 0)}/{stats['eval_turns']}",
        "",
        "## Held-Out Side-by-Side (Untrained Base vs. Trained Sidecar)",
        "",
    ]
    for idx, row in enumerate(eval_rows, start=1):
        lines.extend(
            [
                f"### {idx}. `{row['session_id']}` turn {row['turn_index']}",
                f"**Query:** {row['query']}",
                "",
                "**Untrained base:**",
                "```text",
                row["base_hunch"] or "(empty)",
                "```",
                "",
                "**Trained sidecar:**",
                "```text",
                row["trained_hunch"] or "(empty)",
                "```",
                "",
                f"**Actual follow-up:** {row['actual_followup'] or '(end of session)'}",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_split(data_dir: Path) -> tuple[list[TurnEpisode], list[TurnEpisode]]:
    train = read_episodes_jsonl(data_dir / "train_episodes.jsonl")
    eval_eps = read_episodes_jsonl(data_dir / "eval_episodes.jsonl")
    return train, eval_eps
