from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Literal

import mlx.core as mx
import mlx.optimizers as optim
import mlx_lm
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from limbic_lab.prompts import format_sidecar_prompt
from limbic_lab.schema import ContextTurn, PreferencePair
from limbic_lab.train import (
    LoRAConfig,
    TrainConfig,
    dpo_micro_update,
    evaluate_preference_pairs,
    load_or_attach_lora,
    lora_disabled,
    save_lora_adapter,
)


class SidecarModel:
    def __init__(
        self,
        model_id: str,
        adapter_dir: Path | None = None,
        lora_cfg: LoRAConfig | None = None,
        train_cfg: TrainConfig | None = None,
        prompt_mode: Literal["instruct", "base"] = "instruct",
        max_context_turns: int = 2,
        max_context_chars: int = 1200,
    ) -> None:
        self.model_id = model_id
        self.adapter_dir = adapter_dir
        self.lora_cfg = lora_cfg or LoRAConfig()
        self.train_cfg = train_cfg or TrainConfig()
        self.prompt_mode = prompt_mode
        self.max_context_turns = max_context_turns
        self.max_context_chars = max_context_chars
        self._lock = threading.Lock()

        self.model, self.tokenizer = mlx_lm.load(model_id)
        if adapter_dir is not None and (adapter_dir / "adapter_config.json").exists():
            acfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
            lp = acfg.get("lora_parameters", {})
            self.lora_cfg = LoRAConfig(
                num_layers=int(acfg.get("num_layers", self.lora_cfg.num_layers)),
                rank=int(lp.get("rank", self.lora_cfg.rank)),
                scale=float(lp.get("scale", self.lora_cfg.scale)),
                dropout=float(lp.get("dropout", self.lora_cfg.dropout)),
            )
        load_or_attach_lora(self.model, adapter_dir, self.lora_cfg)
        self.model.eval()
        self.optimizer = optim.AdamW(learning_rate=self.train_cfg.learning_rate)

    def format_prompt(self, context_turns: list[ContextTurn], query: str) -> str:
        return format_sidecar_prompt(
            context_turns=context_turns,
            query=query,
            tokenizer=self.tokenizer,
            mode=self.prompt_mode,
            max_context_turns=self.max_context_turns,
            max_context_chars=self.max_context_chars,
        )

    def generate_hunch(
        self,
        prompt: str,
        max_tokens: int = 96,
        temperature: float = 0.2,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        use_base_only: bool = False,
    ) -> str:
        sampler = make_sampler(temp=temperature, top_p=top_p)
        logits_processors = (
            make_logits_processors(repetition_penalty=repetition_penalty)
            if repetition_penalty and repetition_penalty > 1.0
            else None
        )
        with self._lock:
            if use_base_only:
                with lora_disabled(self.model):
                    text = mlx_lm.generate(
                        self.model,
                        self.tokenizer,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        sampler=sampler,
                        logits_processors=logits_processors,
                        verbose=False,
                    )
            else:
                text = mlx_lm.generate(
                    self.model,
                    self.tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    logits_processors=logits_processors,
                    verbose=False,
                )
            mx.clear_cache()
        return _clean_hunch(text, self.prompt_mode)

    def sample_candidates(
        self,
        prompt: str,
        count: int = 3,
        max_tokens: int = 96,
        temperature: float = 0.85,
        top_p: float = 0.95,
    ) -> list[str]:
        candidates: list[str] = []
        seen: set[str] = set()
        attempts = max(count * 2, count + 2)
        for _ in range(attempts):
            if len(candidates) >= count:
                break
            cand = self.generate_hunch(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            if cand and cand not in seen:
                seen.add(cand)
                candidates.append(cand)
        return candidates

    def update_batch(self, batch: list[PreferencePair]) -> dict[str, float]:
        with self._lock:
            metrics = dpo_micro_update(
                model=self.model,
                tokenizer=self.tokenizer,
                batch=batch,
                optimizer=self.optimizer,
                cfg=self.train_cfg,
            )
            if self.adapter_dir is not None:
                save_lora_adapter(self.model, self.adapter_dir, self.lora_cfg)
        return metrics

    def evaluate_pairs(self, pairs: list[PreferencePair]) -> dict[str, float]:
        with self._lock:
            return evaluate_preference_pairs(
                model=self.model,
                tokenizer=self.tokenizer,
                pairs=pairs,
                cfg=self.train_cfg,
            )

    def none_probability(self, prompt: str, use_base_only: bool = False) -> float:
        prompt_ids = self.tokenizer.encode(prompt)
        none_ids = self.tokenizer.encode("NONE", add_special_tokens=False)
        if not none_ids:
            return 0.0
        full_ids = prompt_ids + none_ids
        tokens = mx.array(full_ids, dtype=mx.int32)[None, :]

        def _score() -> float:
            logits = self.model(tokens[:, :-1])[0].astype(mx.float32)
            targets = tokens[0, 1:]
            start = max(len(prompt_ids) - 1, 0)
            end = start + len(none_ids)
            step_logits = logits[start:end]
            step_targets = targets[start:end]
            log_probs = step_logits - mx.logsumexp(step_logits, axis=-1, keepdims=True)
            chosen_lp = mx.take_along_axis(log_probs, step_targets[:, None], axis=-1).squeeze(-1)
            prob = mx.exp(mx.sum(chosen_lp))
            mx.eval(prob)
            return float(prob.item())

        with self._lock:
            self.model.eval()
            if use_base_only:
                with lora_disabled(self.model):
                    p = _score()
            else:
                p = _score()
            mx.clear_cache()
        return p


def _clean_hunch(raw: str, mode: Literal["instruct", "base"]) -> str:
    text = raw.strip()
    if mode == "base":
        for stop_marker in ("\nRecent context:", "\nUser:", "\nNew user message:", "\nHunch", "\n\n"):
            idx = text.find(stop_marker)
            if idx != -1:
                text = text[:idx].strip()
    return text
