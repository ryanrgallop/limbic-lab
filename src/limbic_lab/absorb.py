from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from limbic_lab.schema import TurnEpisode
from limbic_lab.sidecar import SidecarModel
from limbic_lab.train import _clip_grads, save_lora_adapter


@dataclass
class AbsorbConfig:
    chunk_tokens: int = 1024
    overlap_tokens: int = 64
    grad_accum: int = 4
    learning_rate: float = 1e-5
    min_learning_rate: float = 1e-6
    warmup_fraction: float = 0.05
    epochs: int = 1
    recency_tail_fraction: float = 0.3
    grad_clip_norm: float = 1.0


def _iso_date(created_at: str) -> str:
    raw = created_at.strip()
    if len(raw) >= 10 and raw[4:5] == "-" and raw[7:8] == "-":
        return raw[:10]
    return "unknown-date"


def format_sessions_for_absorption(episodes: list[TurnEpisode]) -> list[tuple[str, str]]:
    """Groups chronological episodes by session into (header, body) text excluding tool outputs."""
    by_session: dict[str, list[TurnEpisode]] = {}
    order: list[str] = []
    for ep in episodes:
        if ep.session_id not in by_session:
            by_session[ep.session_id] = []
            order.append(ep.session_id)
        by_session[ep.session_id].append(ep)

    docs: list[tuple[str, str]] = []
    for sid in order:
        eps = by_session[sid]
        date_str = next((_iso_date(e.created_at) for e in eps if e.created_at), "unknown-date")
        source = eps[0].source if eps else "unknown"
        header = f"[{date_str} | source: {source}]\n"
        parts: list[str] = []
        for ep in eps:
            q = ep.query.strip()
            a = ep.assistant_reply.strip()
            if q:
                parts.append(f"User: {q}")
            if a:
                parts.append(f"Assistant: {a}")
        body = "\n\n".join(parts).strip()
        if body:
            docs.append((header, body))
    return docs


def build_token_chunks(
    docs: list[tuple[str, str]],
    tokenizer,
    chunk_tokens: int = 1024,
    overlap_tokens: int = 64,
) -> list[list[int]]:
    chunks: list[list[int]] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)

    for header, body in docs:
        header_ids = tokenizer.encode(header)
        body_ids = tokenizer.encode(body, add_special_tokens=False)
        if eos_id is not None and (not body_ids or body_ids[-1] != eos_id):
            body_ids = body_ids + [eos_id]

        budget = max(32, chunk_tokens - len(header_ids))
        stride = max(16, budget - max(0, overlap_tokens))
        pos = 0
        while pos < len(body_ids):
            piece = body_ids[pos : pos + budget]
            if len(piece) >= 16:
                chunks.append(header_ids + piece)
            if pos + budget >= len(body_ids):
                break
            pos += stride
    return chunks


def _lr_for_step(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_fraction: float,
) -> float:
    if total_steps <= 1:
        return max_lr
    warmup_steps = max(1, int(round(total_steps * warmup_fraction)))
    if step < warmup_steps:
        return min_lr + (max_lr - min_lr) * (float(step + 1) / float(warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def _chunk_nll_loss(model: nn.Module, token_ids: list[int]) -> mx.array:
    tokens = mx.array(token_ids, dtype=mx.int32)[None, :]
    logits = model(tokens[:, :-1])[0].astype(mx.float32)
    targets = tokens[0, 1:]
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def run_unsupervised_absorption(
    sidecar: SidecarModel,
    train_episodes: list[TurnEpisode],
    out_dir: Path,
    cfg: AbsorbConfig | None = None,
) -> dict:
    cfg = cfg or AbsorbConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_out = out_dir / "adapter"

    docs = format_sessions_for_absorption(train_episodes)
    base_chunks = build_token_chunks(
        docs=docs,
        tokenizer=sidecar.tokenizer,
        chunk_tokens=cfg.chunk_tokens,
        overlap_tokens=cfg.overlap_tokens,
    )

    schedule_chunks: list[list[int]] = []
    for _ in range(max(1, cfg.epochs)):
        schedule_chunks.extend(base_chunks)
    if cfg.recency_tail_fraction > 0.0 and base_chunks:
        tail_n = max(1, int(round(len(base_chunks) * cfg.recency_tail_fraction)))
        schedule_chunks.extend(base_chunks[-tail_n:])

    total_tokens = sum(len(c) for c in schedule_chunks)
    total_opt_steps = max(1, (len(schedule_chunks) + cfg.grad_accum - 1) // cfg.grad_accum)
    loss_and_grad = nn.value_and_grad(sidecar.model, _chunk_nll_loss)
    optimizer = optim.AdamW(learning_rate=cfg.learning_rate)

    sidecar.model.train()
    t_start = time.perf_counter()
    curve: list[dict] = []
    opt_step = 0

    for start_idx in range(0, len(schedule_chunks), cfg.grad_accum):
        micro_batch = schedule_chunks[start_idx : start_idx + cfg.grad_accum]
        inv_m = 1.0 / float(len(micro_batch))
        acc_grads = None
        batch_loss = 0.0

        for chunk in micro_batch:
            loss_val, grads = loss_and_grad(sidecar.model, chunk)
            mx.eval(loss_val, grads)
            batch_loss += float(loss_val.item()) * inv_m
            scaled_g = tree_map(lambda g: g * inv_m, grads)
            acc_grads = (
                scaled_g
                if acc_grads is None
                else tree_map(lambda a, b: a + b, acc_grads, scaled_g)
            )
            mx.eval(acc_grads)
            mx.clear_cache()

        assert acc_grads is not None
        lr_now = _lr_for_step(
            opt_step,
            total_opt_steps,
            cfg.learning_rate,
            cfg.min_learning_rate,
            cfg.warmup_fraction,
        )
        optimizer.learning_rate = lr_now
        acc_grads = _clip_grads(acc_grads, cfg.grad_clip_norm)
        optimizer.update(sidecar.model, acc_grads)
        mx.eval(sidecar.model.parameters(), optimizer.state)
        mx.clear_cache()
        opt_step += 1

        if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
            elapsed = time.perf_counter() - t_start
            entry = {
                "step": opt_step,
                "total_steps": total_opt_steps,
                "lr": round(lr_now, 8),
                "loss": round(batch_loss, 4),
                "elapsed_s": round(elapsed, 1),
            }
            curve.append(entry)
            print(
                f"[absorb step {opt_step}/{total_opt_steps}] "
                f"loss={batch_loss:.3f} lr={lr_now:.2e} elapsed={elapsed:.0f}s",
                flush=True,
            )

    sidecar.model.eval()
    save_lora_adapter(sidecar.model, adapter_out, sidecar.lora_cfg)
    elapsed_total = time.perf_counter() - t_start

    stats = {
        "out_dir": str(out_dir),
        "adapter_dir": str(adapter_out),
        "sessions": len(docs),
        "base_chunks": len(base_chunks),
        "scheduled_chunks": len(schedule_chunks),
        "total_tokens": total_tokens,
        "optimizer_steps": opt_step,
        "elapsed_s": round(elapsed_total, 2),
        "tok_per_s": round(total_tokens / max(elapsed_total, 1e-6), 1),
        "start_loss": curve[0]["loss"] if curve else 0.0,
        "end_loss": curve[-1]["loss"] if curve else 0.0,
    }
    (out_dir / "absorb_stats.json").write_text(
        json.dumps({"stats": stats, "curve": curve}, indent=2) + "\n",
        encoding="utf-8",
    )
    return stats
