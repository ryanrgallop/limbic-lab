from __future__ import annotations

import fcntl
import json
import math
import random
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from limbic_lab.distill import SFTExample
from limbic_lab.prompts import render_context
from limbic_lab.schema import TurnEpisode
from limbic_lab.sidecar import SidecarModel
from limbic_lab.train import _clip_grads, completion_nll_sum, save_lora_adapter


@dataclass
class SFTConfig:
    epochs: int = 4
    grad_accum: int = 8
    learning_rate: float = 2e-5
    min_learning_rate: float = 2e-6
    warmup_fraction: float = 0.05
    grad_clip_norm: float = 1.0
    max_seq_tokens: int = 1024
    max_hunch_tokens: int = 320
    eval_epochs: tuple[int, ...] = ()
    seed: int = 42


def detect_stop_token_id(tokenizer) -> int | None:
    """Detects the model's chat-template assistant turn-end token (e.g. <turn|> for Gemma 4)."""
    eos_fallback = getattr(tokenizer, "eos_token_id", None)
    if getattr(tokenizer, "chat_template", None):
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "MARKER_OK"},
        ]
        rendered = ""
        for kwargs in (
            {"tokenize": False, "enable_thinking": False},
            {"tokenize": False},
        ):
            try:
                rendered = tokenizer.apply_chat_template(msgs, **kwargs)
                break
            except Exception:
                continue
        idx = rendered.find("MARKER_OK")
        if idx != -1:
            tail = rendered[idx + len("MARKER_OK") :].strip()
            if tail:
                ids = tokenizer.encode(tail, add_special_tokens=False)
                if ids:
                    cand = int(ids[0])
                    valid_eos = getattr(tokenizer, "eos_token_ids", None)
                    if not valid_eos or cand in valid_eos:
                        return cand
    return int(eos_fallback) if eos_fallback is not None else None


@contextmanager
def gpu_train_lock(lock_path: Path) -> Iterator[None]:
    """Serializes MLX GPU training runs on a single host."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_fraction: float) -> float:
    if total_steps <= 1:
        return base_lr
    warmup = max(1, int(round(total_steps * warmup_fraction)))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def encode_sft_example(
    sidecar: SidecarModel,
    ex: SFTExample,
    max_seq_tokens: int = 1024,
    stop_token_id: int | None = None,
) -> tuple[list[int], list[int]]:
    prompt = sidecar.format_prompt(ex.context_turns, ex.query)
    prompt_ids = sidecar.tokenizer.encode(prompt)
    target_ids = sidecar.tokenizer.encode(ex.target.strip(), add_special_tokens=False)
    eos_id = stop_token_id if stop_token_id is not None else detect_stop_token_id(sidecar.tokenizer)
    if eos_id is not None and (not target_ids or target_ids[-1] != eos_id):
        target_ids = target_ids + [eos_id]
    if max_seq_tokens > 0 and len(prompt_ids) + len(target_ids) > max_seq_tokens:
        keep_prompt = max(64, max_seq_tokens - len(target_ids))
        prompt_ids = prompt_ids[-keep_prompt:]
    return prompt_ids, target_ids


def evaluate_sft_examples(
    model: nn.Module,
    encoded: list[tuple[list[int], list[int], bool]],
    none_token_id: int | None = None,
) -> dict[str, float]:
    """Computes token-weighted masked target NLL plus token-0 speak/NONE calibration rates."""
    if not encoded:
        return {
            "count": 0,
            "loss": 0.0,
            "pos_loss": 0.0,
            "none_loss": 0.0,
            "pos_speak_rate": 0.0,
            "none_acc": 0.0,
        }
    model.eval()
    tot_nll = 0.0
    tot_toks = 0
    pos_nll = 0.0
    pos_toks = 0
    none_nll = 0.0
    none_toks = 0
    pos_count = 0
    pos_speak = 0
    none_count = 0
    none_hit = 0

    for idx, (p_ids, t_ids, is_none) in enumerate(encoded):
        sum_nll, tok0_logits = completion_nll_sum(model, p_ids, t_ids)
        top0 = mx.argmax(tok0_logits) if none_token_id is not None else None
        if top0 is not None:
            mx.eval(sum_nll, top0)
            pred_is_none = int(top0.item()) == none_token_id
        else:
            mx.eval(sum_nll)
            pred_is_none = False
        val = float(sum_nll.item())
        n_t = max(1, len(t_ids))
        tot_nll += val
        tot_toks += n_t
        if is_none:
            none_nll += val
            none_toks += n_t
            none_count += 1
            if pred_is_none:
                none_hit += 1
        else:
            pos_nll += val
            pos_toks += n_t
            pos_count += 1
            if not pred_is_none:
                pos_speak += 1
        if (idx + 1) % 8 == 0:
            mx.clear_cache()
    mx.clear_cache()
    return {
        "count": len(encoded),
        "loss": tot_nll / max(1, tot_toks),
        "pos_loss": pos_nll / max(1, pos_toks) if pos_toks else 0.0,
        "none_loss": none_nll / max(1, none_toks) if none_toks else 0.0,
        "pos_speak_rate": pos_speak / pos_count if pos_count else 0.0,
        "none_acc": none_hit / none_count if none_count else 0.0,
    }


def sft_micro_step(
    model: nn.Module,
    batch: list[tuple[list[int], list[int]]],
    optimizer: optim.Optimizer,
    grad_clip_norm: float = 1.0,
) -> float:
    """Exact 1-sequence gradient-accumulated per-token cross-entropy step over target tokens.

    Normalizes by total target tokens across the batch so every token (including token 0 of
    a 2-token NONE vs. a 150-token memory) receives identical 1:1 gradient weight.
    """
    if not batch:
        return 0.0

    total_tokens = sum(len(t_ids) for _, t_ids in batch)
    if total_tokens <= 0:
        return 0.0
    inv_tokens = 1.0 / float(total_tokens)

    def _seq_loss(m: nn.Module, p_ids: list[int], t_ids: list[int]) -> mx.array:
        sum_nll, _ = completion_nll_sum(m, p_ids, t_ids)
        return sum_nll * inv_tokens

    vg = nn.value_and_grad(model, _seq_loss)
    acc_grads = None
    loss_sum = 0.0

    model.train()
    for p_ids, t_ids in batch:
        loss_arr, g = vg(model, p_ids, t_ids)
        mx.eval(loss_arr, g)
        loss_sum += float(loss_arr.item())
        acc_grads = g if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, g)
        mx.eval(acc_grads)
        mx.clear_cache()

    assert acc_grads is not None
    acc_grads = _clip_grads(acc_grads, grad_clip_norm)
    optimizer.update(model, acc_grads)
    mx.eval(model.parameters(), optimizer.state)
    mx.clear_cache()
    model.eval()
    return loss_sum


def run_sft_training(
    sidecar: SidecarModel,
    train_examples: list[SFTExample],
    val_examples: list[SFTExample],
    eval_episodes: list[TurnEpisode],
    out_dir: Path,
    cfg: SFTConfig,
    lock_path: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs_dir = out_dir / "epochs"
    best_adapter_dir = out_dir / "adapter"

    stop_token_id = detect_stop_token_id(sidecar.tokenizer)
    none_ids = sidecar.tokenizer.encode("NONE", add_special_tokens=False)
    none_token_id = int(none_ids[0]) if none_ids else None

    train_encoded: list[tuple[list[int], list[int], bool]] = [
        (*encode_sft_example(sidecar, ex, cfg.max_seq_tokens, stop_token_id), ex.target.strip().upper() == "NONE")
        for ex in train_examples
    ]
    val_encoded: list[tuple[list[int], list[int], bool]] = [
        (*encode_sft_example(sidecar, ex, cfg.max_seq_tokens, stop_token_id), ex.target.strip().upper() == "NONE")
        for ex in val_examples
    ]

    steps_per_epoch = max(1, math.ceil(len(train_encoded) / max(1, cfg.grad_accum)))
    total_steps = steps_per_epoch * max(1, cfg.epochs)
    optimizer = optim.AdamW(learning_rate=cfg.learning_rate)
    rng = random.Random(cfg.seed)

    epoch_curve: list[dict] = []
    step_events_path = out_dir / "sft_events.jsonl"
    if step_events_path.exists():
        step_events_path.unlink()

    def _run_body() -> dict:
        # Cap MLX Metal allocator cache so variable-length sequences cannot fragment into OOM.
        mx.set_cache_limit(4 * 1024 * 1024 * 1024)
        t0 = time.perf_counter()
        val0 = evaluate_sft_examples(sidecar.model, val_encoded, none_token_id=none_token_id)
        epoch_curve.append({"epoch": 0, "steps": 0, "train_loss": 0.0, **val0})
        best_val = val0["loss"] if val_encoded else float("inf")
        best_epoch = 0
        save_lora_adapter(sidecar.model, best_adapter_dir, sidecar.lora_cfg)

        global_step = 0
        step_latencies: list[float] = []
        for ep in range(1, cfg.epochs + 1):
            order = list(range(len(train_encoded)))
            rng.shuffle(order)
            ep_losses: list[float] = []

            for start in range(0, len(order), cfg.grad_accum):
                batch_idx = order[start : start + cfg.grad_accum]
                batch = [(train_encoded[i][0], train_encoded[i][1]) for i in batch_idx]
                lr_now = _cosine_lr(
                    global_step,
                    total_steps,
                    cfg.learning_rate,
                    cfg.min_learning_rate,
                    cfg.warmup_fraction,
                )
                optimizer.learning_rate = lr_now
                ts = time.perf_counter()
                loss = sft_micro_step(sidecar.model, batch, optimizer, cfg.grad_clip_norm)
                dt = time.perf_counter() - ts
                step_latencies.append(dt)
                ep_losses.append(loss)
                global_step += 1

                with step_events_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "epoch": ep,
                                "step": global_step,
                                "lr": round(lr_now, 8),
                                "loss": round(loss, 4),
                                "step_s": round(dt, 3),
                            }
                        )
                        + "\n"
                    )

            ep_val = evaluate_sft_examples(sidecar.model, val_encoded, none_token_id=none_token_id)
            mean_train = sum(ep_losses) / max(len(ep_losses), 1)
            row = {
                "epoch": ep,
                "steps": global_step,
                "train_loss": round(mean_train, 4),
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in ep_val.items()},
            }
            epoch_curve.append(row)

            ep_dir = epochs_dir / f"epoch_{ep}"
            save_lora_adapter(sidecar.model, ep_dir, sidecar.lora_cfg)
            if not val_encoded or ep_val["loss"] <= best_val:
                best_val = ep_val["loss"]
                best_epoch = ep
                if best_adapter_dir.exists():
                    shutil.rmtree(best_adapter_dir)
                shutil.copytree(ep_dir, best_adapter_dir)

        elapsed_train = time.perf_counter() - t0

        # Reload best-val adapter weights directly into the existing LoRA modules.
        def _eval_adapter(adapter_path: Path, include_base: bool) -> tuple[list[dict], float]:
            weights = mx.load(str(adapter_path / "adapters.safetensors"))
            sidecar.model.load_weights(list(weights.items()), strict=False)
            mx.eval(sidecar.model.parameters())
            sidecar.model.eval()
            rows: list[dict] = []
            latencies: list[float] = []
            for ep in eval_episodes:
                prompt = sidecar.format_prompt(ep.context_turns, ep.query)
                base_hunch = (
                    sidecar.generate_hunch(
                        prompt=prompt,
                        max_tokens=cfg.max_hunch_tokens,
                        temperature=0.0,
                        use_base_only=True,
                    )
                    if include_base
                    else ""
                )
                th = time.perf_counter()
                trained_hunch = sidecar.generate_hunch(
                    prompt=prompt,
                    max_tokens=cfg.max_hunch_tokens,
                    temperature=0.0,
                    use_base_only=False,
                )
                latencies.append(time.perf_counter() - th)
                rows.append(
                    {
                        "session_id": ep.session_id,
                        "turn_index": ep.turn_index,
                        "context_chars": len(render_context(ep.context_turns, sidecar.max_context_turns, sidecar.max_context_chars))
                        if ep.context_turns
                        else 0,
                        "query": ep.query,
                        "base_hunch": base_hunch,
                        "trained_hunch": trained_hunch,
                        "actual_followup": ep.user_followup,
                    }
                )
            avg_lat = sum(latencies) / max(len(latencies), 1)
            return rows, avg_lat

        eval_rows, avg_hunch_s = _eval_adapter(best_adapter_dir, include_base=True)

        extra_epoch_evals: dict[str, dict] = {}
        for extra_ep in cfg.eval_epochs:
            ep_dir = epochs_dir / f"epoch_{extra_ep}"
            if ep_dir.exists() and extra_ep != best_epoch:
                ex_rows, ex_lat = _eval_adapter(ep_dir, include_base=False)
                for r, base_r in zip(ex_rows, eval_rows):
                    r["base_hunch"] = base_r["base_hunch"]
                ex_none = sum(1 for r in ex_rows if r["trained_hunch"].strip().upper().rstrip(".") == "NONE")
                (out_dir / f"sft_comparison_epoch_{extra_ep}.json").write_text(
                    json.dumps(
                        {"stats": {"epoch": extra_ep, "avg_hunch_s": round(ex_lat, 3), "trained_none_count": ex_none}, "eval": ex_rows},
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                extra_epoch_evals[str(extra_ep)] = {
                    "avg_hunch_s": round(ex_lat, 3),
                    "trained_none_count": ex_none,
                }

        # Leave best adapter loaded at exit.
        best_weights = mx.load(str(best_adapter_dir / "adapters.safetensors"))
        sidecar.model.load_weights(list(best_weights.items()), strict=False)
        mx.eval(sidecar.model.parameters())
        sidecar.model.eval()

        base_none = sum(1 for r in eval_rows if r["base_hunch"].strip().upper().rstrip(".") == "NONE")
        trained_none = sum(1 for r in eval_rows if r["trained_hunch"].strip().upper().rstrip(".") == "NONE")
        stats = {
            "model": sidecar.model_id,
            "lora_rank": sidecar.lora_cfg.rank,
            "lora_layers": sidecar.lora_cfg.num_layers,
            "lora_scale": sidecar.lora_cfg.scale,
            "train_examples": len(train_encoded),
            "val_examples": len(val_encoded),
            "epochs": cfg.epochs,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val, 4) if best_val != float("inf") else 0.0,
            "total_steps": global_step,
            "train_elapsed_s": round(elapsed_train, 1),
            "avg_step_s": round(sum(step_latencies) / max(len(step_latencies), 1), 3),
            "avg_hunch_s": round(avg_hunch_s, 3),
            "eval_turns": len(eval_rows),
            "base_none_count": base_none,
            "trained_none_count": trained_none,
            "extra_epoch_evals": extra_epoch_evals,
            "epoch_curve": epoch_curve,
        }

        (out_dir / "sft_comparison.json").write_text(
            json.dumps({"stats": stats, "eval": eval_rows}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _write_sft_report(out_dir / "sft_report.md", stats, eval_rows)
        return stats

    if lock_path is not None:
        with gpu_train_lock(lock_path):
            return _run_body()
    return _run_body()


def _write_sft_report(path: Path, stats: dict, eval_rows: list[dict]) -> None:
    lines = [
        "# Sidecar Distilled SFT Report",
        "",
        f"- Model: `{stats['model']}` (LoRA rank={stats['lora_rank']}, layers={stats['lora_layers']}, scale={stats['lora_scale']})",
        f"- Train examples: {stats['train_examples']} | Val examples: {stats['val_examples']}",
        f"- Best epoch: {stats['best_epoch']} / {stats['epochs']} (best val loss: {stats['best_val_loss']:.4f})",
        f"- Training time: {stats['train_elapsed_s']:.1f}s ({stats['avg_step_s']:.2f}s/step) | Avg hunch latency: {stats['avg_hunch_s']:.3f}s",
        f"- Held-out NONE count: base={stats['base_none_count']}/{stats['eval_turns']}, trained={stats['trained_none_count']}/{stats['eval_turns']}",
        "",
        "## Validation Curve",
        "",
        "| Epoch | Steps | Train Loss | Val Loss | Val Pos Loss | Val NONE Loss | Val Speak% | Val NONE Acc% |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in stats["epoch_curve"]:
        lines.append(
            f"| {row['epoch']} | {row['steps']} | {row['train_loss']:.4f} | "
            f"{row['loss']:.4f} | {row['pos_loss']:.4f} | {row['none_loss']:.4f} | "
            f"{100*row.get('pos_speak_rate', 0.0):.1f}% | {100*row.get('none_acc', 0.0):.1f}% |"
        )
    lines.extend(["", "## Held-Out Real Turns (Untrained Base vs. Distilled SFT)", ""])
    for i, r in enumerate(eval_rows, start=1):
        ctx_tag = "turn 0 — empty context" if r["turn_index"] == 0 else f"turn {r['turn_index']} — ctx: {r['context_chars']} chars"
        lines.extend(
            [
                f"### {i}. `{r['session_id']}` ({ctx_tag})",
                f"**Query:** {r['query'].strip()[:500]}",
                "",
                "**Untrained base:**",
                "```text",
                r["base_hunch"],
                "```",
                "",
                "**Distilled SFT:**",
                "```text",
                r["trained_hunch"],
                "```",
                "",
                f"**Actual follow-up:** {(r['actual_followup'] or '(end of session)').strip()[:350]}",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
