from __future__ import annotations

import json
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

from limbic_lab.schema import PreferencePair

_LORA_TYPES = (LoRALinear, LoRAEmbedding, LoRASwitchLinear)


@dataclass
class LoRAConfig:
    num_layers: int = 16
    rank: int = 8
    scale: float = 16.0
    dropout: float = 0.0


@dataclass
class TrainConfig:
    learning_rate: float = 2e-5
    beta: float = 0.1
    nll_weight: float = 0.2
    steps_per_update: int = 2
    batch_size: int = 4
    replay_ratio: float = 0.75
    grad_clip_norm: float = 1.0


def attach_lora(model: nn.Module, cfg: LoRAConfig) -> None:
    model.freeze()
    lora_params = {
        "rank": cfg.rank,
        "scale": cfg.scale,
        "dropout": cfg.dropout,
    }
    linear_to_lora_layers(model, cfg.num_layers, lora_params)


def load_or_attach_lora(
    model: nn.Module,
    adapter_dir: Path | None,
    cfg: LoRAConfig,
) -> None:
    if adapter_dir is not None and (adapter_dir / "adapters.safetensors").exists():
        model.freeze()
        load_adapters(model, str(adapter_dir))
    else:
        attach_lora(model, cfg)


def save_lora_adapter(model: nn.Module, adapter_dir: Path, cfg: LoRAConfig) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    config_payload = {
        "fine_tune_type": "lora",
        "num_layers": cfg.num_layers,
        "lora_parameters": {
            "rank": cfg.rank,
            "scale": cfg.scale,
            "dropout": cfg.dropout,
        },
    }
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(config_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    trainable = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), trainable)


@contextmanager
def lora_disabled(model: nn.Module) -> Iterator[None]:
    """Temporarily zeroes LoRA scales to evaluate the exact frozen reference model with zero extra RAM."""
    saved: list[tuple[nn.Module, float]] = []
    for _, module in model.named_modules():
        if isinstance(module, _LORA_TYPES):
            saved.append((module, module.scale))
            module.scale = 0.0
    try:
        yield
    finally:
        for module, orig_scale in saved:
            module.scale = orig_scale


def completion_logprob(
    model: nn.Module,
    prompt_ids: list[int],
    completion_ids: list[int],
) -> tuple[mx.array, mx.array]:
    """Returns (sum_logprob, mean_nll) strictly over completion tokens."""
    if not completion_ids:
        zero = mx.array(0.0, dtype=mx.float32)
        return zero, zero

    full_ids = prompt_ids + completion_ids
    tokens = mx.array(full_ids, dtype=mx.int32)[None, :]
    logits = model(tokens[:, :-1])[0].astype(mx.float32)
    targets = tokens[0, 1:]

    start = max(len(prompt_ids) - 1, 0)
    end = start + len(completion_ids)
    comp_logits = logits[start:end]
    comp_targets = targets[start:end]

    log_probs = comp_logits - mx.logsumexp(comp_logits, axis=-1, keepdims=True)
    chosen_lp = mx.take_along_axis(log_probs, comp_targets[:, None], axis=-1).squeeze(-1)
    sum_lp = mx.sum(chosen_lp)
    mean_nll = -mx.mean(chosen_lp)
    return sum_lp, mean_nll


def _clip_grads(grads: dict, max_norm: float) -> dict:
    if max_norm <= 0:
        return grads
    leaves = [v for _, v in tree_flatten(grads)]
    if not leaves:
        return grads
    total_norm_sq = sum(mx.sum(g.astype(mx.float32) ** 2) for g in leaves)
    total_norm = mx.sqrt(total_norm_sq)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), max_norm / (total_norm + 1e-6))

    def _scale(node):
        if isinstance(node, dict):
            return {k: _scale(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_scale(v) for v in node]
        return node * scale.astype(node.dtype)

    return _scale(grads)


def _encode_pair(tokenizer, pair: PreferencePair) -> tuple[list[int], list[int], list[int]]:
    prompt_ids = tokenizer.encode(pair.prompt)
    chosen_ids = tokenizer.encode(pair.chosen, add_special_tokens=False)
    rejected_ids = tokenizer.encode(pair.rejected, add_special_tokens=False)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        if not chosen_ids or chosen_ids[-1] != eos_id:
            chosen_ids = chosen_ids + [eos_id]
        if not rejected_ids or rejected_ids[-1] != eos_id:
            rejected_ids = rejected_ids + [eos_id]
    return prompt_ids, chosen_ids, rejected_ids


def sample_replay_batch(
    new_pairs: list[PreferencePair],
    replay_buffer: list[PreferencePair],
    batch_size: int,
    replay_ratio: float,
    rng: random.Random,
) -> list[PreferencePair]:
    if not new_pairs and not replay_buffer:
        return []
    new_ids = {p.pair_id for p in new_pairs}
    older = [p for p in replay_buffer if p.pair_id not in new_ids]

    target_replay = min(len(older), int(round(batch_size * replay_ratio)))
    target_new = min(len(new_pairs), max(1, batch_size - target_replay))

    chosen_new = rng.sample(new_pairs, target_new) if len(new_pairs) > target_new else list(new_pairs)
    remaining = max(0, batch_size - len(chosen_new))
    replay_pick = rng.sample(older, min(len(older), remaining)) if remaining > 0 else []
    batch = chosen_new + replay_pick
    rng.shuffle(batch)
    return batch


def dpo_micro_update(
    model: nn.Module,
    tokenizer,
    batch: list[PreferencePair],
    optimizer: optim.Optimizer,
    cfg: TrainConfig,
) -> dict[str, float]:
    if not batch:
        return {"loss": 0.0, "dpo_loss": 0.0, "nll_loss": 0.0, "margin": 0.0}

    encoded = [_encode_pair(tokenizer, p) for p in batch]

    ref_scores: list[tuple[mx.array, mx.array]] = []
    with lora_disabled(model):
        for prompt_ids, chosen_ids, rejected_ids in encoded:
            ref_c, _ = completion_logprob(model, prompt_ids, chosen_ids)
            ref_r, _ = completion_logprob(model, prompt_ids, rejected_ids)
            ref_scores.append((mx.stop_gradient(ref_c), mx.stop_gradient(ref_r)))
    mx.eval(*[x for pair in ref_scores for x in pair])

    def loss_fn(m: nn.Module):
        total_dpo = mx.array(0.0, dtype=mx.float32)
        total_nll = mx.array(0.0, dtype=mx.float32)
        total_margin = mx.array(0.0, dtype=mx.float32)
        for (prompt_ids, chosen_ids, rejected_ids), (ref_c, ref_r) in zip(encoded, ref_scores):
            pol_c, nll_c = completion_logprob(m, prompt_ids, chosen_ids)
            pol_r, _ = completion_logprob(m, prompt_ids, rejected_ids)
            margin = (pol_c - ref_c) - (pol_r - ref_r)
            dpo = -nn.log_sigmoid(cfg.beta * margin)
            total_dpo = total_dpo + dpo
            total_nll = total_nll + nll_c
            total_margin = total_margin + margin

        n = float(len(encoded))
        mean_dpo = total_dpo / n
        mean_nll = total_nll / n
        mean_margin = total_margin / n
        total = mean_dpo + cfg.nll_weight * mean_nll
        return total, (mean_dpo, mean_nll, mean_margin)

    value_and_grad = nn.value_and_grad(model, loss_fn)
    last_metrics = {"loss": 0.0, "dpo_loss": 0.0, "nll_loss": 0.0, "margin": 0.0}
    model.train()
    for _ in range(cfg.steps_per_update):
        (loss, (dpo_l, nll_l, margin)), grads = value_and_grad(model)
        grads = _clip_grads(grads, cfg.grad_clip_norm)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss, dpo_l, nll_l, margin)
        last_metrics = {
            "loss": float(loss.item()),
            "dpo_loss": float(dpo_l.item()),
            "nll_loss": float(nll_l.item()),
            "margin": float(margin.item()),
        }
    model.eval()
    return last_metrics


class ReplayBuffer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.pairs: list[PreferencePair] = []
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        self.pairs.append(PreferencePair.from_dict(json.loads(line)))

    def append(self, pair: PreferencePair) -> None:
        self.pairs.append(pair)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")
