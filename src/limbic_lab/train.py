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
from mlx.utils import tree_flatten, tree_map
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
    learning_rate: float = 5e-6
    beta: float = 2.0
    nll_weight: float = 0.2
    steps_per_update: int = 1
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


def completion_nll_sum(
    model: nn.Module,
    prompt_ids: list[int],
    completion_ids: list[int],
) -> tuple[mx.array, mx.array]:
    """Returns (sum_nll, token0_logits) strictly over completion tokens."""
    if not completion_ids:
        zero = mx.array(0.0, dtype=mx.float32)
        return zero, zero

    full_ids = prompt_ids + completion_ids
    tokens = mx.array(full_ids, dtype=mx.int32)[None, :]
    raw_logits = model(tokens[:, :-1])[0]
    targets = tokens[0, 1:]

    start = max(len(prompt_ids) - 1, 0)
    end = start + len(completion_ids)
    comp_logits = raw_logits[start:end].astype(mx.float32)
    comp_targets = targets[start:end]

    log_probs = comp_logits - mx.logsumexp(comp_logits, axis=-1, keepdims=True)
    chosen_lp = mx.take_along_axis(log_probs, comp_targets[:, None], axis=-1).squeeze(-1)
    return -mx.sum(chosen_lp), comp_logits[0]


def completion_logprob(
    model: nn.Module,
    prompt_ids: list[int],
    completion_ids: list[int],
) -> tuple[mx.array, mx.array]:
    """Returns length-normalized (mean_logprob, mean_nll) strictly over completion tokens."""
    if not completion_ids:
        zero = mx.array(0.0, dtype=mx.float32)
        return zero, zero
    sum_nll, _ = completion_nll_sum(model, prompt_ids, completion_ids)
    mean_nll = sum_nll / float(len(completion_ids))
    return -mean_nll, mean_nll


def _clip_grads(grads: dict, max_norm: float) -> dict:
    if max_norm <= 0:
        return grads
    leaves = [v for _, v in tree_flatten(grads)]
    if not leaves:
        return grads
    total_norm_sq = sum(mx.sum(g.astype(mx.float32) ** 2) for g in leaves)
    total_norm = mx.sqrt(total_norm_sq)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), max_norm / (total_norm + 1e-6))
    return tree_map(lambda g: g * scale.astype(g.dtype), grads)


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

    # Always train on all pending new pairs (up to batch_size) so newly gated lessons
    # are never silently skipped, then fill remaining slots with older replay pairs.
    chosen_new = (
        rng.sample(new_pairs, batch_size)
        if len(new_pairs) > batch_size
        else list(new_pairs)
    )
    max_replay_slots = max(0, batch_size - len(chosen_new))
    desired_replay = int(round(batch_size * replay_ratio))
    target_replay = min(len(older), max_replay_slots, max(desired_replay, max_replay_slots))
    replay_pick = rng.sample(older, target_replay) if target_replay > 0 else []
    batch = chosen_new + replay_pick
    rng.shuffle(batch)
    return batch


def evaluate_preference_pairs(
    model: nn.Module,
    tokenizer,
    pairs: list[PreferencePair],
    cfg: TrainConfig,
) -> dict[str, float]:
    if not pairs:
        return {
            "count": 0,
            "loss": 0.0,
            "dpo_loss": 0.0,
            "nll_loss": 0.0,
            "margin": 0.0,
            "accuracy": 0.0,
        }

    encoded = [_encode_pair(tokenizer, p) for p in pairs]
    ref_scores: list[tuple[float, float]] = []
    model.eval()
    with lora_disabled(model):
        for prompt_ids, chosen_ids, rejected_ids in encoded:
            ref_c, _ = completion_logprob(model, prompt_ids, chosen_ids)
            ref_r, _ = completion_logprob(model, prompt_ids, rejected_ids)
            mx.eval(ref_c, ref_r)
            ref_scores.append((float(ref_c.item()), float(ref_r.item())))
    mx.clear_cache()

    sum_dpo = 0.0
    sum_nll = 0.0
    sum_margin = 0.0
    wins = 0
    for (prompt_ids, chosen_ids, rejected_ids), (ref_c, ref_r) in zip(encoded, ref_scores):
        pol_c_arr, nll_c_arr = completion_logprob(model, prompt_ids, chosen_ids)
        pol_r_arr, _ = completion_logprob(model, prompt_ids, rejected_ids)
        mx.eval(pol_c_arr, nll_c_arr, pol_r_arr)

        margin = (float(pol_c_arr.item()) - ref_c) - (float(pol_r_arr.item()) - ref_r)
        dpo_l = float((-nn.log_sigmoid(mx.array(cfg.beta * margin, dtype=mx.float32))).item())
        sum_dpo += dpo_l
        sum_nll += float(nll_c_arr.item())
        sum_margin += margin
        if margin > 0.0:
            wins += 1
    mx.clear_cache()

    n = float(len(encoded))
    mean_dpo = sum_dpo / n
    mean_nll = sum_nll / n
    return {
        "count": len(encoded),
        "loss": mean_dpo + cfg.nll_weight * mean_nll,
        "dpo_loss": mean_dpo,
        "nll_loss": mean_nll,
        "margin": sum_margin / n,
        "accuracy": wins / n,
    }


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

    ref_scores: list[tuple[float, float]] = []
    with lora_disabled(model):
        for prompt_ids, chosen_ids, rejected_ids in encoded:
            ref_c, _ = completion_logprob(model, prompt_ids, chosen_ids)
            ref_r, _ = completion_logprob(model, prompt_ids, rejected_ids)
            mx.eval(ref_c, ref_r)
            ref_scores.append((float(ref_c.item()), float(ref_r.item())))
    mx.clear_cache()

    # Exact chain-rule decomposition of DPO + NLL into 1-sequence backward passes so peak Metal RAM
    # stays O(1 sequence) regardless of batch size or prompt length.
    def _chosen_obj(m: nn.Module, p_ids: list[int], c_ids: list[int], coeff: float) -> mx.array:
        mean_lp, _ = completion_logprob(m, p_ids, c_ids)
        return coeff * mean_lp

    def _rejected_obj(m: nn.Module, p_ids: list[int], r_ids: list[int], coeff: float) -> mx.array:
        mean_lp, _ = completion_logprob(m, p_ids, r_ids)
        return coeff * mean_lp

    chosen_vg = nn.value_and_grad(model, _chosen_obj)
    rejected_vg = nn.value_and_grad(model, _rejected_obj)

    inv_n = 1.0 / float(len(encoded))
    last_metrics = {"loss": 0.0, "dpo_loss": 0.0, "nll_loss": 0.0, "margin": 0.0}

    model.train()
    for _ in range(cfg.steps_per_update):
        acc_grads = None
        sum_dpo = 0.0
        sum_nll = 0.0
        sum_margin = 0.0

        for (prompt_ids, chosen_ids, rejected_ids), (ref_c, ref_r) in zip(encoded, ref_scores):
            pol_c_arr, nll_c_arr = completion_logprob(model, prompt_ids, chosen_ids)
            pol_r_arr, _ = completion_logprob(model, prompt_ids, rejected_ids)
            mx.eval(pol_c_arr, nll_c_arr, pol_r_arr)

            pol_c = float(pol_c_arr.item())
            pol_r = float(pol_r_arr.item())
            nll_c = float(nll_c_arr.item())
            margin = (pol_c - ref_c) - (pol_r - ref_r)
            beta_m = mx.array(cfg.beta * margin, dtype=mx.float32)
            dpo_loss = float((-nn.log_sigmoid(beta_m)).item())
            dpo_weight = float((cfg.beta * mx.sigmoid(-beta_m)).item())

            sum_dpo += dpo_loss
            sum_nll += nll_c
            sum_margin += margin

            chosen_coeff = (-dpo_weight - cfg.nll_weight) * inv_n
            rejected_coeff = (+dpo_weight) * inv_n

            _, g_c = chosen_vg(model, prompt_ids, chosen_ids, chosen_coeff)
            mx.eval(g_c)
            acc_grads = g_c if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, g_c)
            mx.eval(acc_grads)
            mx.clear_cache()

            _, g_r = rejected_vg(model, prompt_ids, rejected_ids, rejected_coeff)
            mx.eval(g_r)
            acc_grads = tree_map(lambda a, b: a + b, acc_grads, g_r)
            mx.eval(acc_grads)
            mx.clear_cache()

        assert acc_grads is not None
        acc_grads = _clip_grads(acc_grads, cfg.grad_clip_norm)
        optimizer.update(model, acc_grads)
        mx.eval(model.parameters(), optimizer.state)
        mx.clear_cache()

        mean_dpo = sum_dpo * inv_n
        mean_nll = sum_nll * inv_n
        mean_margin = sum_margin * inv_n
        last_metrics = {
            "loss": mean_dpo + cfg.nll_weight * mean_nll,
            "dpo_loss": mean_dpo,
            "nll_loss": mean_nll,
            "margin": mean_margin,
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
