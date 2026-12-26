from __future__ import annotations

import json
import random
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from limbic_lab.prompts import reformat_prompt_for_base
from limbic_lab.replay import _is_none_hunch
from limbic_lab.schema import ContextTurn, PreferencePair, TurnEpisode
from limbic_lab.sidecar import SidecarModel
from limbic_lab.train import ReplayBuffer, save_lora_adapter


def compute_recency_weights(
    count: int,
    min_weight: float = 1.0,
    max_weight: float = 2.5,
) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [max_weight]
    step = (max_weight - min_weight) / float(count - 1)
    return [min_weight + step * i for i in range(count)]


def build_consolidation_batches(
    pairs: list[PreferencePair],
    batch_size: int = 6,
    silence_fraction: float = 0.25,
    recency_min: float = 1.0,
    recency_max: float = 2.5,
    steps_per_epoch: int | None = None,
    rng: random.Random | None = None,
) -> list[list[PreferencePair]]:
    if not pairs or batch_size <= 0:
        return []
    rng = rng or random.Random(42)

    silence_pairs = [p for p in pairs if p.source == "silence" or _is_none_hunch(p.chosen)]
    content_pairs = [p for p in pairs if p not in silence_pairs]
    content_weights = compute_recency_weights(
        len(content_pairs), min_weight=recency_min, max_weight=recency_max
    )

    n_steps = steps_per_epoch or max(1, (len(pairs) + batch_size - 1) // batch_size)
    batches: list[list[PreferencePair]] = []

    # Negative silence_fraction keeps the natural silence ratio inside one recency-weighted pool.
    if silence_fraction < 0.0:
        all_weights = compute_recency_weights(
            len(pairs), min_weight=recency_min, max_weight=recency_max
        )
        for _ in range(n_steps):
            pool_idx = list(range(len(pairs)))
            pool_w = list(all_weights)
            picks = min(batch_size, len(pool_idx))
            batch: list[PreferencePair] = []
            for _ in range(picks):
                chosen_pos = rng.choices(range(len(pool_idx)), weights=pool_w, k=1)[0]
                batch.append(pairs[pool_idx.pop(chosen_pos)])
                pool_w.pop(chosen_pos)
            rng.shuffle(batch)
            batches.append(batch)
        return batches

    for step_idx in range(n_steps):
        batch: list[PreferencePair] = []
        if silence_pairs and silence_fraction > 0.0:
            exact = batch_size * silence_fraction
            base_n = int(exact)
            extra = 1 if rng.random() < (exact - base_n) else 0
            n_silence = min(len(silence_pairs), batch_size, base_n + extra)
            if n_silence > 0:
                batch.extend(rng.sample(silence_pairs, n_silence))

        needed_content = batch_size - len(batch)
        if needed_content > 0 and content_pairs:
            # Sample content pairs without replacement within a batch using recency weights.
            pool_idx = list(range(len(content_pairs)))
            pool_w = list(content_weights)
            picks = min(needed_content, len(pool_idx))
            for _ in range(picks):
                chosen_pos = rng.choices(range(len(pool_idx)), weights=pool_w, k=1)[0]
                batch.append(content_pairs[pool_idx.pop(chosen_pos)])
                pool_w.pop(chosen_pos)

        if len(batch) < batch_size and silence_pairs:
            rem = batch_size - len(batch)
            extra_s = rng.choices(silence_pairs, k=rem)
            batch.extend(extra_s)

        rng.shuffle(batch)
        batches.append(batch)

    return batches


def _snapshot_trainable(sidecar: SidecarModel) -> list[tuple[str, mx.array]]:
    snap: list[tuple[str, mx.array]] = []
    for k, v in tree_flatten(sidecar.model.trainable_parameters()):
        mx.eval(v)
        snap.append((k, mx.array(v)))
    return snap


def _restore_trainable(sidecar: SidecarModel, snap: list[tuple[str, mx.array]]) -> None:
    sidecar.model.load_weights(snap, strict=False)
    mx.eval(sidecar.model.parameters())


def _read_val_pairs(path: Path) -> list[PreferencePair]:
    pairs: list[PreferencePair] = []
    if not path.exists():
        return pairs
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                pairs.append(PreferencePair.from_dict(json.loads(line)))
    return pairs


def _load_eval_episodes_from_run(
    src_run_dir: Path,
    eval_episodes: list[TurnEpisode],
) -> tuple[list[TurnEpisode], dict[tuple[str, int], dict]]:
    comp_path = src_run_dir / "eval_comparison.json"
    prior_by_key: dict[tuple[str, int], dict] = {}
    ordered_keys: list[tuple[str, int]] = []
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        for row in comp.get("eval", []):
            key = (row["session_id"], int(row["turn_index"]))
            prior_by_key[key] = row
            ordered_keys.append(key)

    ep_map = {(ep.session_id, ep.turn_index): ep for ep in eval_episodes}
    if ordered_keys:
        matched = [ep_map[k] for k in ordered_keys if k in ep_map]
        if matched:
            return matched, prior_by_key
    return eval_episodes, prior_by_key


def run_sleep_consolidation(
    sidecar: SidecarModel,
    src_run_dir: Path,
    out_dir: Path,
    eval_episodes: list[TurnEpisode],
    epochs: int = 3,
    batch_size: int = 6,
    silence_fraction: float = 0.25,
    recency_min: float = 1.0,
    recency_max: float = 2.5,
    max_hunch_tokens: int = 96,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_out = out_dir / "adapter"
    sidecar.adapter_dir = None

    replay_pairs = ReplayBuffer(src_run_dir / "replay_buffer.jsonl").pairs
    val_pairs = _read_val_pairs(src_run_dir / "val_pairs.jsonl")
    if sidecar.prompt_mode == "base":
        replay_pairs = [
            PreferencePair(
                **{**p.to_dict(), "prompt": reformat_prompt_for_base(p.prompt)}
            )
            for p in replay_pairs
        ]
        val_pairs = [
            PreferencePair(
                **{**p.to_dict(), "prompt": reformat_prompt_for_base(p.prompt)}
            )
            for p in val_pairs
        ]
    matched_eval, prior_by_key = _load_eval_episodes_from_run(src_run_dir, eval_episodes)
    fresh_baseline = sidecar.prompt_mode == "base"

    # Measure pre-sleep (epoch 0) P(NONE) and hunches on the exact held-out turns before modifying weights.
    wake_eval_cache: dict[tuple[str, int], dict] = {}
    for ep in matched_eval:
        key = (ep.session_id, ep.turn_index)
        prompt = sidecar.format_prompt(ep.context_turns, ep.query)
        prior = prior_by_key.get(key, {})
        base_hunch = None if fresh_baseline else prior.get("base_hunch")
        if base_hunch is None:
            base_hunch = sidecar.generate_hunch(
                prompt, max_tokens=max_hunch_tokens, temperature=0.0, use_base_only=True
            )
        wake_hunch = None if fresh_baseline else prior.get("trained_hunch")
        if wake_hunch is None:
            wake_hunch = sidecar.generate_hunch(
                prompt, max_tokens=max_hunch_tokens, temperature=0.0, use_base_only=False
            )
        wake_eval_cache[key] = {
            "prompt": prompt,
            "ctx_chars": prior.get("ctx_chars", 0 if not ep.context_turns else len(prompt)),
            "base_hunch": base_hunch,
            "wake_hunch": wake_hunch,
            "wake_p_none": round(sidecar.none_probability(prompt, use_base_only=False), 4),
        }

    epoch_curve: list[dict] = []
    v0 = sidecar.evaluate_pairs(val_pairs) if val_pairs else {}
    best_val_loss = float(v0.get("loss", float("inf")))
    best_epoch = 0
    best_weights = _snapshot_trainable(sidecar)
    save_lora_adapter(sidecar.model, adapter_out, sidecar.lora_cfg)

    if v0:
        epoch_curve.append({"epoch": 0, "updates": 0, **v0})
        print(
            f"[sleep epoch=0 (wake)] loss={v0['loss']:.3f} dpo={v0['dpo_loss']:.3f} "
            f"nll={v0['nll_loss']:.2f} margin={v0['margin']:+.3f} acc={v0['accuracy']:.2f}",
            flush=True,
        )

    rng = random.Random(seed)
    total_updates = 0
    update_latencies: list[float] = []

    for ep_idx in range(1, epochs + 1):
        batches = build_consolidation_batches(
            pairs=replay_pairs,
            batch_size=batch_size,
            silence_fraction=silence_fraction,
            recency_min=recency_min,
            recency_max=recency_max,
            rng=rng,
        )
        train_losses: list[float] = []
        for b_idx, batch in enumerate(batches, start=1):
            t0 = time.perf_counter()
            m = sidecar.update_batch(batch)
            update_latencies.append(time.perf_counter() - t0)
            train_losses.append(m["loss"])
            total_updates += 1
            if b_idx % 10 == 0 or b_idx == len(batches):
                print(
                    f"[sleep epoch={ep_idx}/{epochs} step={b_idx}/{len(batches)}] "
                    f"batch_loss={m['loss']:.3f} margin={m['margin']:+.3f}",
                    flush=True,
                )

        if val_pairs:
            vm = sidecar.evaluate_pairs(val_pairs)
            entry = {
                "epoch": ep_idx,
                "updates": total_updates,
                "train_loss_avg": round(sum(train_losses) / max(len(train_losses), 1), 4),
                **vm,
            }
            epoch_curve.append(entry)
            print(
                f"[sleep epoch={ep_idx} val] loss={vm['loss']:.3f} dpo={vm['dpo_loss']:.3f} "
                f"nll={vm['nll_loss']:.2f} margin={vm['margin']:+.3f} acc={vm['accuracy']:.2f}",
                flush=True,
            )
            if vm["loss"] < best_val_loss:
                best_val_loss = float(vm["loss"])
                best_epoch = ep_idx
                best_weights = _snapshot_trainable(sidecar)
                save_lora_adapter(sidecar.model, adapter_out, sidecar.lora_cfg)
        else:
            best_epoch = ep_idx
            best_weights = _snapshot_trainable(sidecar)
            save_lora_adapter(sidecar.model, adapter_out, sidecar.lora_cfg)

    _restore_trainable(sidecar, best_weights)

    eval_rows: list[dict] = []
    for ep in matched_eval:
        key = (ep.session_id, ep.turn_index)
        cached = wake_eval_cache[key]
        prompt = cached["prompt"]
        sleep_hunch = sidecar.generate_hunch(
            prompt, max_tokens=max_hunch_tokens, temperature=0.0, use_base_only=False
        )
        sleep_p_none = round(sidecar.none_probability(prompt, use_base_only=False), 4)
        eval_rows.append(
            {
                "session_id": ep.session_id,
                "turn_index": ep.turn_index,
                "ctx_chars": cached["ctx_chars"],
                "query": ep.query,
                "base_hunch": cached["base_hunch"],
                "wake_hunch": cached["wake_hunch"],
                "wake_p_none": cached["wake_p_none"],
                "sleep_hunch": sleep_hunch,
                "sleep_p_none": sleep_p_none,
                "actual_followup": ep.user_followup,
            }
        )

    stats = {
        "src_run_dir": str(src_run_dir),
        "out_dir": str(out_dir),
        "replay_pairs": len(replay_pairs),
        "silence_pairs": sum(1 for p in replay_pairs if p.source == "silence" or _is_none_hunch(p.chosen)),
        "val_pairs": len(val_pairs),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "total_updates": total_updates,
        "update_latency_s_avg": round(
            sum(update_latencies) / max(len(update_latencies), 1), 3
        ),
        "eval_turns": len(eval_rows),
        "eval_base_none": sum(1 for r in eval_rows if _is_none_hunch(r["base_hunch"])),
        "eval_wake_none": sum(1 for r in eval_rows if _is_none_hunch(r["wake_hunch"])),
        "eval_sleep_none": sum(1 for r in eval_rows if _is_none_hunch(r["sleep_hunch"])),
        "eval_changed_vs_wake": sum(
            1 for r in eval_rows if r["wake_hunch"] != r["sleep_hunch"]
        ),
        "eval_unique_sleep_hunches": len(
            {r["sleep_hunch"] for r in eval_rows if r["sleep_hunch"]}
        ),
        "wake_p_none_avg": round(
            sum(r["wake_p_none"] for r in eval_rows) / max(len(eval_rows), 1), 4
        ),
        "sleep_p_none_avg": round(
            sum(r["sleep_p_none"] for r in eval_rows) / max(len(eval_rows), 1), 4
        ),
    }
    if epoch_curve:
        best_pt = next((pt for pt in epoch_curve if pt["epoch"] == best_epoch), epoch_curve[-1])
        stats["best_val_loss"] = round(best_pt["loss"], 4)
        stats["best_val_dpo"] = round(best_pt["dpo_loss"], 4)
        stats["best_val_nll"] = round(best_pt["nll_loss"], 4)
        stats["best_val_margin"] = round(best_pt["margin"], 4)
        stats["best_val_accuracy"] = round(best_pt["accuracy"], 4)

    (out_dir / "sleep_comparison.json").write_text(
        json.dumps(
            {"stats": stats, "epoch_curve": epoch_curve, "eval": eval_rows},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_sleep_report(out_dir / "sleep_report.md", stats, epoch_curve, eval_rows)
    return stats


def _write_sleep_report(
    path: Path,
    stats: dict,
    epoch_curve: list[dict],
    eval_rows: list[dict],
) -> None:
    lines = [
        "# Sidecar Offline Sleep Consolidation Eval",
        "",
        f"- Source replay pairs: {stats['replay_pairs']} (silence pairs: {stats['silence_pairs']})",
        f"- Fixed held-out validation pairs: {stats['val_pairs']}",
        f"- Epochs run: {stats['epochs']} (best checkpoint: epoch {stats['best_epoch']}, total updates: {stats['total_updates']})",
        f"- Avg LoRA update latency: {stats['update_latency_s_avg']}s",
        f"- Silence (NONE) count: base={stats['eval_base_none']}/{stats['eval_turns']}, wake={stats['eval_wake_none']}/{stats['eval_turns']}, sleep={stats['eval_sleep_none']}/{stats['eval_turns']}",
        f"- Changed vs. wake-only: {stats['eval_changed_vs_wake']}/{stats['eval_turns']} (unique sleep hunches: {stats['eval_unique_sleep_hunches']}/{stats['eval_turns']})",
        f"- Avg P(NONE): wake={stats['wake_p_none_avg']:.3f}, sleep={stats['sleep_p_none_avg']:.3f}",
        "",
    ]

    if epoch_curve:
        lines.extend(
            [
                "## Validation Curve Across Sleep Epochs",
                "",
                "| Epoch | Updates | Val Loss | Val DPO | Val NLL | Val Margin | Val Acc |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pt in epoch_curve:
            lines.append(
                f"| {pt['epoch']} | {pt['updates']} | {pt['loss']:.3f} | "
                f"{pt['dpo_loss']:.3f} | {pt['nll_loss']:.2f} | "
                f"{pt['margin']:+.3f} | {pt['accuracy']:.2f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Held-Out Side-by-Side (Untrained Base vs. Wake-Only vs. Wake+Sleep)",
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
                f"**Wake-only** (`P(NONE)={row['wake_p_none']:.3f}`):",
                "```text",
                row["wake_hunch"] or "(empty)",
                "```",
                "",
                f"**Wake + Sleep (best epoch {stats['best_epoch']})** (`P(NONE)={row['sleep_p_none']:.3f}`):",
                "```text",
                row["sleep_hunch"] or "(empty)",
                "```",
                "",
                f"**Actual follow-up:** {row['actual_followup'] or '(end of session)'}",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
