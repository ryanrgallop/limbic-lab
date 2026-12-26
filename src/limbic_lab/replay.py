from __future__ import annotations

import json
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from limbic_lab.extract import read_episodes_jsonl
from limbic_lab.judge import OpenAIJudgeClient
from limbic_lab.prompts import render_context
from limbic_lab.schema import PreferencePair, TurnEpisode
from limbic_lab.sidecar import SidecarModel
from limbic_lab.train import ReplayBuffer, sample_replay_batch


def select_diverse_turns(
    episodes: list[TurnEpisode],
    max_turns_per_session: int = 0,
    max_total: int = 0,
    from_end: bool = True,
) -> list[TurnEpisode]:
    if max_turns_per_session > 0:
        counts: dict[str, int] = {}
        filtered: list[TurnEpisode] = []
        for ep in episodes:
            seen = counts.get(ep.session_id, 0)
            if seen < max_turns_per_session:
                filtered.append(ep)
                counts[ep.session_id] = seen + 1
    else:
        filtered = list(episodes)

    if max_total > 0 and len(filtered) > max_total:
        filtered = filtered[-max_total:] if from_end else filtered[:max_total]
    return filtered


def _is_none_hunch(text: str) -> bool:
    return text.strip().upper().rstrip(".") == "NONE"


def _build_fixed_val_pairs(
    sidecar: SidecarModel,
    judge: OpenAIJudgeClient,
    eval_episodes: list[TurnEpisode],
    candidate_count: int,
    max_hunch_tokens: int,
    judge_workers: int = 4,
) -> list[PreferencePair]:
    """Creates a frozen held-out preference set using only untrained base samples before any LoRA step."""
    prepared: list[tuple[TurnEpisode, str, str, list[str]]] = []
    for ep in eval_episodes:
        prompt = sidecar.format_prompt(ep.context_turns, ep.query)
        live = sidecar.generate_hunch(
            prompt,
            max_tokens=max_hunch_tokens,
            temperature=0.0,
            use_base_only=True,
        )
        cands = sidecar.sample_candidates(
            prompt,
            count=candidate_count,
            max_tokens=max_hunch_tokens,
        )
        prepared.append((ep, prompt, live, cands))

    def _eval_one(item: tuple[TurnEpisode, str, str, list[str]]):
        ep, prompt, live, cands = item
        verdict = judge.evaluate(
            episode=ep,
            live_hunch=live,
            candidate_hunches=cands,
            max_context_turns=sidecar.max_context_turns,
            max_context_chars=sidecar.max_context_chars,
        )
        return ep, prompt, verdict

    if judge_workers > 1 and len(prepared) > 1:
        with ThreadPoolExecutor(max_workers=judge_workers) as pool:
            results = list(pool.map(_eval_one, prepared))
    else:
        results = [_eval_one(item) for item in prepared]

    pairs: list[PreferencePair] = []
    for ep, prompt, verdict in results:
        if verdict.action != "skip":
            pairs.append(
                PreferencePair(
                    pair_id=f"val-{len(pairs)}",
                    session_id=ep.session_id,
                    turn_index=ep.turn_index,
                    created_at=ep.created_at,
                    prompt=prompt,
                    chosen=verdict.chosen,
                    rejected=verdict.rejected,
                    source=verdict.action,
                    reason=verdict.reason,
                )
            )
    return pairs


def _should_accept_silence(
    replay_pairs: list[PreferencePair],
    max_silence_ratio: float,
) -> bool:
    if max_silence_ratio <= 0.0:
        return False
    if len(replay_pairs) < 3:
        return True
    existing_silence = sum(1 for p in replay_pairs if p.source == "silence")
    return (existing_silence + 1) / (len(replay_pairs) + 1) <= max_silence_ratio


def run_offline_replay(
    sidecar: SidecarModel,
    judge: OpenAIJudgeClient,
    train_episodes: list[TurnEpisode],
    eval_episodes: list[TurnEpisode],
    run_dir: Path,
    candidate_count: int = 3,
    max_hunch_tokens: int = 96,
    update_every: int = 2,
    val_every: int = 4,
    max_silence_ratio: float = 0.3,
    judge_workers: int = 4,
    seed: int = 42,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    replay_buffer = ReplayBuffer(run_dir / "replay_buffer.jsonl")
    events_path = run_dir / "replay_events.jsonl"
    rng = random.Random(seed)

    val_pairs = _build_fixed_val_pairs(
        sidecar=sidecar,
        judge=judge,
        eval_episodes=eval_episodes,
        candidate_count=candidate_count,
        max_hunch_tokens=max_hunch_tokens,
        judge_workers=judge_workers,
    )
    (run_dir / "val_pairs.jsonl").write_text(
        "\n".join(json.dumps(p.to_dict(), ensure_ascii=False) for p in val_pairs)
        + ("\n" if val_pairs else ""),
        encoding="utf-8",
    )

    val_curve: list[dict] = []
    if val_pairs:
        v0 = sidecar.evaluate_pairs(val_pairs)
        val_curve.append({"update": 0, "turn": 0, **v0})
        print(
            f"[val update=0] pairs={len(val_pairs)} loss={v0['loss']:.3f} "
            f"dpo={v0['dpo_loss']:.3f} nll={v0['nll_loss']:.2f} "
            f"margin={v0['margin']:+.3f} acc={v0['accuracy']:.2f}",
            flush=True,
        )

    stats = {
        "train_turns": len(train_episodes),
        "train_sessions": len({e.session_id for e in train_episodes}),
        "eval_turns": len(eval_episodes),
        "eval_sessions": len({e.session_id for e in eval_episodes}),
        "val_pairs": len(val_pairs),
        "skipped": 0,
        "judge_parse_errors": 0,
        "silence": 0,
        "silence_capped": 0,
        "ranked": 0,
        "grounded_fallback": 0,
        "updates": 0,
        "hunch_latency_s_avg": 0.0,
        "update_latency_s_avg": 0.0,
        "eval_changed_hunches": 0,
        "eval_unique_trained_hunches": 0,
        "eval_base_none": 0,
        "eval_trained_none": 0,
    }
    hunch_latencies: list[float] = []
    update_latencies: list[float] = []
    pending_new: list[PreferencePair] = []

    def _run_update(turn_num: int) -> dict[str, float]:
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
        pending_new.clear()

        if val_pairs and val_every > 0 and stats["updates"] % val_every == 0:
            vm = sidecar.evaluate_pairs(val_pairs)
            val_curve.append({"update": stats["updates"], "turn": turn_num, **vm})
            print(
                f"[val update={stats['updates']}] loss={vm['loss']:.3f} "
                f"dpo={vm['dpo_loss']:.3f} nll={vm['nll_loss']:.2f} "
                f"margin={vm['margin']:+.3f} acc={vm['accuracy']:.2f}",
                flush=True,
            )
        return metrics

    chunk_size = max(1, judge_workers)
    with events_path.open("w", encoding="utf-8") as log_fh:
        for chunk_start in range(0, len(train_episodes), chunk_size):
            chunk = train_episodes[chunk_start : chunk_start + chunk_size]
            prepared: list[tuple[int, TurnEpisode, str, str, list[str]]] = []
            for offset, ep in enumerate(chunk):
                idx = chunk_start + offset
                prompt = sidecar.format_prompt(ep.context_turns, ep.query)
                t0 = time.perf_counter()
                live_hunch = sidecar.generate_hunch(prompt, max_tokens=max_hunch_tokens)
                hunch_latencies.append(time.perf_counter() - t0)
                candidates = sidecar.sample_candidates(
                    prompt,
                    count=candidate_count,
                    max_tokens=max_hunch_tokens,
                )
                prepared.append((idx, ep, prompt, live_hunch, candidates))

            def _judge_item(item: tuple[int, TurnEpisode, str, str, list[str]]):
                idx, ep, prompt, live_hunch, candidates = item
                verdict = judge.evaluate(
                    episode=ep,
                    live_hunch=live_hunch,
                    candidate_hunches=candidates,
                    max_context_turns=sidecar.max_context_turns,
                    max_context_chars=sidecar.max_context_chars,
                )
                return idx, ep, prompt, live_hunch, candidates, verdict

            if judge_workers > 1 and len(prepared) > 1:
                with ThreadPoolExecutor(max_workers=judge_workers) as pool:
                    judged_items = list(pool.map(_judge_item, prepared))
            else:
                judged_items = [_judge_item(item) for item in prepared]

            for idx, ep, prompt, live_hunch, candidates, verdict in judged_items:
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
                elif verdict.action == "silence" and not _should_accept_silence(
                    replay_buffer.pairs, max_silence_ratio
                ):
                    stats["skipped"] += 1
                    stats["silence_capped"] += 1
                    event["action"] = "silence_capped"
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
                        event["train_metrics"] = _run_update(idx + 1)

                log_fh.write(json.dumps(event, ensure_ascii=False) + "\n")
                log_fh.flush()
                if (idx + 1) % 5 == 0 or idx + 1 == len(train_episodes):
                    print(
                        f"[train {idx + 1}/{len(train_episodes)}] "
                        f"skip={stats['skipped']} silence={stats['silence']} "
                        f"rank={stats['ranked']} fallback={stats['grounded_fallback']} "
                        f"updates={stats['updates']}",
                        flush=True,
                    )

        if pending_new:
            _run_update(len(train_episodes))

    if val_pairs and (not val_curve or val_curve[-1]["update"] != stats["updates"]):
        vm = sidecar.evaluate_pairs(val_pairs)
        val_curve.append({"update": stats["updates"], "turn": len(train_episodes), **vm})
        print(
            f"[val final update={stats['updates']}] loss={vm['loss']:.3f} "
            f"dpo={vm['dpo_loss']:.3f} nll={vm['nll_loss']:.2f} "
            f"margin={vm['margin']:+.3f} acc={vm['accuracy']:.2f}",
            flush=True,
        )

    eval_rows: list[dict] = []
    for ep in eval_episodes:
        ctx_rendered = render_context(
            ep.context_turns,
            max_turns=sidecar.max_context_turns,
            max_chars=sidecar.max_context_chars,
        )
        ctx_chars = 0 if ctx_rendered == "(new session)" else len(ctx_rendered)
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
                "ctx_chars": ctx_chars,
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
    stats["eval_base_none"] = sum(1 for r in eval_rows if _is_none_hunch(r["base_hunch"]))
    stats["eval_trained_none"] = sum(1 for r in eval_rows if _is_none_hunch(r["trained_hunch"]))
    if val_curve:
        stats["val_final_loss"] = round(val_curve[-1]["loss"], 4)
        stats["val_final_margin"] = round(val_curve[-1]["margin"], 4)
        stats["val_final_accuracy"] = round(val_curve[-1]["accuracy"], 4)

    (run_dir / "eval_comparison.json").write_text(
        json.dumps(
            {"stats": stats, "val_curve": val_curve, "eval": eval_rows},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(run_dir / "eval_report.md", stats, val_curve, eval_rows)
    return stats


def _write_markdown_report(
    path: Path,
    stats: dict,
    val_curve: list[dict],
    eval_rows: list[dict],
) -> None:
    lines = [
        "# Sidecar Offline Replay Eval",
        "",
        f"- Train turns: {stats['train_turns']} across {stats.get('train_sessions', '?')} sessions",
        f"- Eval turns: {stats['eval_turns']} across {stats.get('eval_sessions', '?')} sessions",
        f"- Fixed held-out validation pairs: {stats.get('val_pairs', 0)}",
        f"- Gate skipped: {stats['skipped']} (parse errors: {stats.get('judge_parse_errors', 0)}, silence-capped: {stats.get('silence_capped', 0)})",
        f"- Silence penalties (NONE): {stats.get('silence', 0)}",
        f"- Sample ranked: {stats['ranked']}",
        f"- Grounded fallback: {stats['grounded_fallback']}",
        f"- LoRA micro-updates: {stats['updates']}",
        f"- Avg hunch latency: {stats.get('hunch_latency_s_avg', 0.0)}s",
        f"- Avg LoRA update latency: {stats.get('update_latency_s_avg', 0.0)}s",
        f"- Eval hunches changed vs. base: {stats.get('eval_changed_hunches', 0)}/{stats['eval_turns']}",
        f"- Unique trained eval hunches: {stats.get('eval_unique_trained_hunches', 0)}/{stats['eval_turns']}",
        f"- Silence (NONE) count: base={stats.get('eval_base_none', 0)}, trained={stats.get('eval_trained_none', 0)}",
        "",
    ]

    if val_curve:
        lines.extend(
            [
                "## Fixed Held-Out Validation Curve",
                "",
                "| Update | Turn | Loss | DPO | NLL | Margin | Accuracy |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pt in val_curve:
            lines.append(
                f"| {pt['update']} | {pt['turn']} | {pt['loss']:.3f} | "
                f"{pt['dpo_loss']:.3f} | {pt['nll_loss']:.2f} | "
                f"{pt['margin']:+.3f} | {pt['accuracy']:.2f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Held-Out Side-by-Side (Untrained Base vs. Trained Sidecar)",
            "",
        ]
    )
    for idx, row in enumerate(eval_rows, start=1):
        ctx_tag = (
            "turn 0 — empty context"
            if row.get("ctx_chars", 0) == 0
            else f"turn {row['turn_index']} — ctx: {row['ctx_chars']} chars"
        )
        lines.extend(
            [
                f"### {idx}. `{row['session_id']}` ({ctx_tag})",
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
