from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import uvicorn

from limbic_lab.absorb import AbsorbConfig, run_unsupervised_absorption
from limbic_lab.consolidate import run_sleep_consolidation
from limbic_lab.distill import (
    build_sft_dataset,
    distill_docs_dir,
    distill_transcript_episodes,
    distill_whole_sessions,
    generate_adversarial_nones,
    read_memory_cards,
    read_sft_examples,
    write_jsonl,
)
from limbic_lab.extract import (
    extract_antigravity_sessions,
    extract_claude_code_sessions,
    extract_generic_jsonl,
    extract_omb_sqlite_sessions,
    merge_sessions_chronologically,
    read_episodes_jsonl,
    split_sessions_chronologically,
    write_episodes_jsonl,
)
from limbic_lab.judge import OpenAIJudgeClient
from limbic_lab.replay import load_split, run_offline_replay, select_diverse_turns
from limbic_lab.schema import default_data_dir
from limbic_lab.scorecard import load_candidate_run, run_blind_scorecard
from limbic_lab.server import create_app
from limbic_lab.sft import SFTConfig, run_sft_training
from limbic_lab.sidecar import SidecarModel
from limbic_lab.train import LoRAConfig, TrainConfig


def _cmd_extract(args: argparse.Namespace) -> None:
    groups = []
    per_source_max = args.max_sessions_per_source or None

    if args.source == "antigravity" or args.antigravity_dir:
        brain_dir = Path(args.antigravity_dir or args.transcript_dir).expanduser()
        groups.append(
            extract_antigravity_sessions(
                brain_dir=brain_dir,
                min_user_turns=args.min_user_turns,
                max_sessions=per_source_max,
            )
        )
    if args.source == "omb-sqlite" or args.omb_db:
        db_path = Path(args.omb_db or args.input).expanduser()
        groups.append(
            extract_omb_sqlite_sessions(
                db_path=db_path,
                min_user_turns=args.min_user_turns,
                max_sessions=per_source_max,
            )
        )
    if args.source == "claude-code" or args.claude_dir:
        c_dir = Path(args.claude_dir or args.input).expanduser()
        groups.append(
            extract_claude_code_sessions(
                projects_dir=c_dir,
                min_user_turns=args.min_user_turns,
                max_sessions=per_source_max,
                before_iso=args.before_iso,
            )
        )
    if args.source == "generic" or args.generic_input:
        generic_path = Path(args.generic_input or args.input).expanduser()
        groups.append(
            extract_generic_jsonl(
                input_path=generic_path,
                min_user_turns=args.min_user_turns,
                max_sessions=per_source_max,
            )
        )

    sessions = merge_sessions_chronologically(
        *groups,
        max_sessions=args.max_sessions or None,
    )
    train_eps, eval_eps = split_sessions_chronologically(
        sessions, eval_fraction=args.eval_fraction
    )
    data_dir = Path(args.data_dir).expanduser()
    write_episodes_jsonl(train_eps, data_dir / "train_episodes.jsonl")
    write_episodes_jsonl(eval_eps, data_dir / "eval_episodes.jsonl")

    by_source: dict[str, int] = {}
    for sess in sessions:
        src = sess[0].source if sess else "unknown"
        by_source[src] = by_source.get(src, 0) + 1

    summary = {
        "sessions": len(sessions),
        "sessions_by_source": by_source,
        "train_episodes": len(train_eps),
        "eval_episodes": len(eval_eps),
        "data_dir": str(data_dir),
    }
    print(json.dumps(summary, indent=2))


def _cmd_replay(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).expanduser()
    train_eps, eval_eps = load_split(data_dir)
    train_eps = select_diverse_turns(
        train_eps,
        max_turns_per_session=args.max_turns_per_session,
        max_total=args.max_train_turns,
        from_end=True,
    )
    eval_eps = select_diverse_turns(
        eval_eps,
        max_turns_per_session=args.max_turns_per_session,
        max_total=args.max_eval_turns,
        from_end=False,
    )

    run_id = args.run_id or datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = data_dir / "runs" / run_id
    adapter_dir = run_dir / "adapter"
    start_adapter = Path(args.start_adapter).expanduser() if args.start_adapter else adapter_dir

    sidecar = SidecarModel(
        model_id=args.model,
        adapter_dir=start_adapter,
        lora_cfg=LoRAConfig(
            num_layers=args.lora_layers,
            rank=args.lora_rank,
            scale=args.lora_scale,
        ),
        train_cfg=TrainConfig(
            learning_rate=args.lr,
            beta=args.beta,
            nll_weight=args.nll_weight,
            steps_per_update=args.steps_per_update,
            batch_size=args.batch_size,
            replay_ratio=args.replay_ratio,
        ),
        prompt_mode=args.prompt_mode,
        max_context_turns=args.max_context_turns,
        max_context_chars=args.max_context_chars,
    )
    sidecar.adapter_dir = adapter_dir
    judge = OpenAIJudgeClient(
        base_url=args.judge_url,
        model=args.judge_model,
        api_key=args.judge_api_key,
    )
    stats = run_offline_replay(
        sidecar=sidecar,
        judge=judge,
        train_episodes=train_eps,
        eval_episodes=eval_eps,
        run_dir=run_dir,
        candidate_count=args.candidates,
        max_hunch_tokens=args.max_hunch_tokens,
        update_every=args.update_every,
        val_every=args.val_every,
        max_silence_ratio=args.max_silence_ratio,
        judge_workers=args.judge_workers,
    )
    print(json.dumps({"run_dir": str(run_dir), **stats}, indent=2))


def _cmd_consolidate(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).expanduser()
    src_run_dir = Path(args.src_run_dir).expanduser()
    out_dir = (
        Path(args.out_dir).expanduser()
        if args.out_dir
        else src_run_dir.parent / f"{src_run_dir.name}-sleep"
    )
    _, eval_eps = load_split(data_dir)
    if args.max_eval_turns:
        eval_eps = select_diverse_turns(
            eval_eps,
            max_turns_per_session=args.max_turns_per_session,
            max_total=args.max_eval_turns,
            from_end=False,
        )

    start_adapter = (
        Path(args.start_adapter).expanduser()
        if args.start_adapter
        else (None if args.from_base else src_run_dir / "adapter")
    )
    sidecar = SidecarModel(
        model_id=args.model,
        adapter_dir=start_adapter,
        lora_cfg=LoRAConfig(
            num_layers=args.lora_layers,
            rank=args.lora_rank,
            scale=args.lora_scale,
        ),
        train_cfg=TrainConfig(
            learning_rate=args.lr,
            beta=args.beta,
            nll_weight=args.nll_weight,
            steps_per_update=args.steps_per_update,
            batch_size=args.batch_size,
            replay_ratio=args.replay_ratio,
        ),
        prompt_mode=args.prompt_mode,
        max_context_turns=args.max_context_turns,
        max_context_chars=args.max_context_chars,
    )
    stats = run_sleep_consolidation(
        sidecar=sidecar,
        src_run_dir=src_run_dir,
        out_dir=out_dir,
        eval_episodes=eval_eps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        silence_fraction=args.silence_fraction,
        recency_min=args.recency_min,
        recency_max=args.recency_max,
        max_hunch_tokens=args.max_hunch_tokens,
    )
    print(json.dumps(stats, indent=2))


def _cmd_absorb(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).expanduser()
    if args.train_episodes:
        from limbic_lab.extract import read_episodes_jsonl
        train_eps = read_episodes_jsonl(Path(args.train_episodes).expanduser())
    else:
        train_eps, _ = load_split(data_dir)
    if args.max_train_turns:
        train_eps = train_eps[-args.max_train_turns :]

    run_id = args.run_id or datetime.now(timezone.utc).strftime("absorb-%Y%m%d-%H%M%S")
    out_dir = data_dir / "runs" / run_id
    start_adapter = Path(args.start_adapter).expanduser() if args.start_adapter else None

    sidecar = SidecarModel(
        model_id=args.model,
        adapter_dir=start_adapter,
        lora_cfg=LoRAConfig(
            num_layers=args.lora_layers,
            rank=args.lora_rank,
            scale=args.lora_scale,
            dropout=args.lora_dropout,
        ),
        prompt_mode=args.prompt_mode,
        max_context_turns=args.max_context_turns,
        max_context_chars=args.max_context_chars,
    )
    stats = run_unsupervised_absorption(
        sidecar=sidecar,
        train_episodes=train_eps,
        out_dir=out_dir,
        cfg=AbsorbConfig(
            chunk_tokens=args.chunk_tokens,
            overlap_tokens=args.overlap_tokens,
            grad_accum=args.grad_accum,
            learning_rate=args.lr,
            min_learning_rate=args.min_lr,
            warmup_fraction=args.warmup_fraction,
            epochs=args.epochs,
            recency_tail_fraction=args.recency_tail_fraction,
        ),
    )
    print(json.dumps(stats, indent=2))


def _cmd_distill(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else data_dir / "distilled"
    out_dir.mkdir(parents=True, exist_ok=True)

    cards = []
    natural_nones = []
    adv_nones = []

    if args.rebuild_from:
        src_dir = Path(args.rebuild_from).expanduser()
        cards = read_memory_cards(src_dir / "memory_bank.jsonl")
        for split_name in ("sft_train.jsonl", "sft_val.jsonl"):
            p = src_dir / split_name
            if p.exists():
                for ex in read_sft_examples(p):
                    if ex.kind == "natural_none":
                        natural_nones.append(ex)
                    elif ex.kind == "adversarial_none":
                        adv_nones.append(ex)
    else:
        if args.docs_dir:
            doc_cards = distill_docs_dir(
                docs_dir=Path(args.docs_dir).expanduser(),
                llm_url=args.judge_url,
                llm_model=args.judge_model,
                llm_api_key=args.judge_api_key,
                max_chunks=args.max_doc_chunks,
                workers=args.workers,
            )
            cards.extend(doc_cards)

        if args.train_episodes or not args.docs_only:
            if args.train_episodes:
                train_eps = read_episodes_jsonl(Path(args.train_episodes).expanduser())
            else:
                train_eps, _ = load_split(data_dir)
            if args.session_mode:
                tr_cards, nat_nones = distill_whole_sessions(
                    episodes=train_eps,
                    llm_url=args.judge_url,
                    llm_model=args.judge_model,
                    llm_api_key=args.judge_api_key,
                    max_sessions=args.max_sessions,
                    workers=args.workers,
                )
            else:
                selected = select_diverse_turns(
                    train_eps,
                    max_turns_per_session=args.max_turns_per_session,
                    max_total=args.max_transcript_turns,
                    from_end=True,
                )
                tr_cards, nat_nones = distill_transcript_episodes(
                    episodes=selected,
                    llm_url=args.judge_url,
                    llm_model=args.judge_model,
                    llm_api_key=args.judge_api_key,
                    workers=args.workers,
                    max_context_turns=args.max_context_turns,
                    max_context_chars=args.max_context_chars,
                )
            cards.extend(tr_cards)
            natural_nones.extend(nat_nones)

        domains = [c.domain for c in cards]
        pos_est = sum(len(c.cues) for c in cards)
        adv_target = args.adversarial_nones
        if adv_target < 0:
            desired_total_nones = int(round(pos_est * args.none_fraction / max(1.0 - args.none_fraction, 0.05)))
            adv_target = max(25, desired_total_nones - len(natural_nones) + 50, desired_total_nones // 2 + 25)

        adv_nones = generate_adversarial_nones(
            domains=domains,
            target_count=adv_target,
            llm_url=args.judge_url,
            llm_model=args.judge_model,
            llm_api_key=args.judge_api_key,
            workers=min(4, args.workers),
        )

    train_ex, val_ex, stats = build_sft_dataset(
        cards=cards,
        natural_nones=natural_nones,
        adversarial_nones=adv_nones,
        target_none_fraction=args.none_fraction,
        val_fraction=args.val_fraction,
        split_mode=args.split_mode,
        max_val_positives=args.max_val_positives,
        exclude_none_pattern=args.exclude_none_pattern,
        balance_context=not args.no_balance_context,
        seed=args.seed,
    )

    write_jsonl((c.to_dict() for c in cards), out_dir / "memory_bank.jsonl")
    write_jsonl((e.to_dict() for e in train_ex), out_dir / "sft_train.jsonl")
    write_jsonl((e.to_dict() for e in val_ex), out_dir / "sft_val.jsonl")
    (out_dir / "distill_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(out_dir), **stats}, indent=2))


def _cmd_sft(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).expanduser()
    dataset_dir = Path(args.dataset_dir).expanduser()
    train_ex = read_sft_examples(dataset_dir / "sft_train.jsonl")
    val_ex = read_sft_examples(dataset_dir / "sft_val.jsonl") if (dataset_dir / "sft_val.jsonl").exists() else []
    if args.max_train_examples:
        train_ex = train_ex[: args.max_train_examples]

    _, eval_eps = load_split(data_dir)
    if args.max_eval_turns:
        eval_eps = select_diverse_turns(
            eval_eps,
            max_turns_per_session=args.max_turns_per_session,
            max_total=args.max_eval_turns,
            from_end=False,
        )

    run_id = args.run_id or datetime.now(timezone.utc).strftime("sft-%Y%m%d-%H%M%S")
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else data_dir / "runs" / run_id
    start_adapter = Path(args.start_adapter).expanduser() if args.start_adapter else None

    sidecar = SidecarModel(
        model_id=args.model,
        adapter_dir=start_adapter,
        lora_cfg=LoRAConfig(
            num_layers=args.lora_layers,
            rank=args.lora_rank,
            scale=args.lora_scale,
            dropout=args.lora_dropout,
        ),
        prompt_mode=args.prompt_mode,
        max_context_turns=args.max_context_turns,
        max_context_chars=args.max_context_chars,
    )
    eval_epochs = tuple(
        int(x.strip()) for x in args.eval_epochs.split(",") if x.strip()
    ) if args.eval_epochs else ()
    lock_path = data_dir / ".mlx_train.lock" if not args.no_lock else None
    stats = run_sft_training(
        sidecar=sidecar,
        train_examples=train_ex,
        val_examples=val_ex,
        eval_episodes=eval_eps,
        out_dir=out_dir,
        cfg=SFTConfig(
            epochs=args.epochs,
            grad_accum=args.grad_accum,
            learning_rate=args.lr,
            min_learning_rate=args.min_lr,
            warmup_fraction=args.warmup_fraction,
            max_seq_tokens=args.max_seq_tokens,
            max_hunch_tokens=args.max_hunch_tokens,
            eval_epochs=eval_epochs,
            seed=args.seed,
        ),
        lock_path=lock_path,
    )
    print(json.dumps({"out_dir": str(out_dir), **stats}, indent=2))


def _cmd_scorecard(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).expanduser()
    eval_path = (
        Path(args.eval_episodes).expanduser()
        if args.eval_episodes
        else data_dir / "eval_episodes.jsonl"
    )
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else data_dir / "runs" / "suite-scorecard"
    runs = []
    for spec in args.run:
        # Format: label=path[:field]
        label, rest = spec.split("=", 1)
        if "::" in rest:
            p_str, field = rest.rsplit("::", 1)
        else:
            p_str, field = rest, "auto"
        runs.append(load_candidate_run(label.strip(), Path(p_str).expanduser(), field=field.strip()))

    summary = run_blind_scorecard(
        runs=runs,
        eval_episodes_path=eval_path,
        out_dir=out_dir,
        judge_url=args.judge_url,
        judge_model=args.judge_model,
        judge_api_key=args.judge_api_key,
        judge_workers=args.judge_workers,
    )
    print(json.dumps({"out_dir": str(out_dir), **summary}, indent=2))


def _cmd_serve(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).expanduser()
    adapter_dir = Path(args.adapter_dir).expanduser() if args.adapter_dir else data_dir / "live_adapter"
    sidecar = SidecarModel(
        model_id=args.model,
        adapter_dir=adapter_dir,
        lora_cfg=LoRAConfig(
            num_layers=args.lora_layers,
            rank=args.lora_rank,
            scale=args.lora_scale,
        ),
        train_cfg=TrainConfig(
            learning_rate=args.lr,
            beta=args.beta,
            nll_weight=args.nll_weight,
            steps_per_update=args.steps_per_update,
            batch_size=args.batch_size,
            replay_ratio=args.replay_ratio,
        ),
        prompt_mode=args.prompt_mode,
        max_context_turns=args.max_context_turns,
        max_context_chars=args.max_context_chars,
    )
    judge = (
        OpenAIJudgeClient(
            base_url=args.judge_url,
            model=args.judge_model,
            api_key=args.judge_api_key,
        )
        if args.judge_url and args.judge_model
        else None
    )
    app = create_app(
        sidecar=sidecar,
        judge=judge,
        data_dir=data_dir,
        candidate_count=args.candidates,
        max_hunch_tokens=args.max_hunch_tokens,
        update_every=args.update_every,
    )
    uvicorn.run(app, host=args.host, port=args.port)


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-mode", choices=["instruct", "base"], default="instruct")
    parser.add_argument("--max-context-turns", type=int, default=2)
    parser.add_argument("--max-context-chars", type=int, default=1200)
    parser.add_argument("--max-hunch-tokens", type=int, default=96)
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--lora-layers", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-scale", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--nll-weight", type=float, default=0.2)
    parser.add_argument("--steps-per-update", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--replay-ratio", type=float, default=0.5)
    parser.add_argument("--update-every", type=int, default=2)
    parser.add_argument("--judge-url", default=os.environ.get("LIMBIC_JUDGE_URL", ""))
    parser.add_argument("--judge-model", default=os.environ.get("LIMBIC_JUDGE_MODEL", ""))
    parser.add_argument("--judge-api-key", default=os.environ.get("LIMBIC_JUDGE_API_KEY", "not-needed"))
    parser.add_argument("--data-dir", default=str(default_data_dir()))


def main() -> None:
    parser = argparse.ArgumentParser(prog="limbic-lab")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--source", choices=["antigravity", "omb-sqlite", "claude-code", "generic", "multi"], default="multi")
    p_ext.add_argument("--transcript-dir", default="~/.gemini/antigravity/brain")
    p_ext.add_argument("--antigravity-dir", default="")
    p_ext.add_argument("--omb-db", default="")
    p_ext.add_argument("--claude-dir", default="")
    p_ext.add_argument("--before-iso", default="")
    p_ext.add_argument("--generic-input", default="")
    p_ext.add_argument("--input", default="")
    p_ext.add_argument("--min-user-turns", type=int, default=2)
    p_ext.add_argument("--max-sessions", type=int, default=30)
    p_ext.add_argument("--max-sessions-per-source", type=int, default=0)
    p_ext.add_argument("--eval-fraction", type=float, default=0.2)
    p_ext.add_argument("--data-dir", default=str(default_data_dir()))
    p_ext.set_defaults(func=_cmd_extract)

    p_rep = sub.add_parser("replay")
    _add_model_args(p_rep)
    p_rep.add_argument("--run-id", default="")
    p_rep.add_argument("--start-adapter", default="")
    p_rep.add_argument("--max-turns-per-session", type=int, default=0)
    p_rep.add_argument("--max-train-turns", type=int, default=0)
    p_rep.add_argument("--max-eval-turns", type=int, default=0)
    p_rep.add_argument("--val-every", type=int, default=4)
    p_rep.add_argument("--max-silence-ratio", type=float, default=0.3)
    p_rep.add_argument("--judge-workers", type=int, default=4)
    p_rep.set_defaults(func=_cmd_replay)

    p_con = sub.add_parser("consolidate")
    _add_model_args(p_con)
    p_con.add_argument("--src-run-dir", required=True)
    p_con.add_argument("--out-dir", default="")
    p_con.add_argument("--start-adapter", default="")
    p_con.add_argument("--from-base", action="store_true")
    p_con.add_argument("--epochs", type=int, default=3)
    p_con.add_argument("--silence-fraction", type=float, default=-1.0)
    p_con.add_argument("--recency-min", type=float, default=1.0)
    p_con.add_argument("--recency-max", type=float, default=2.5)
    p_con.add_argument("--max-turns-per-session", type=int, default=2)
    p_con.add_argument("--max-eval-turns", type=int, default=0)
    p_con.set_defaults(func=_cmd_consolidate)

    p_abs = sub.add_parser("absorb")
    _add_model_args(p_abs)
    p_abs.add_argument("--run-id", default="")
    p_abs.add_argument("--start-adapter", default="")
    p_abs.add_argument("--train-episodes", default="")
    p_abs.add_argument("--max-train-turns", type=int, default=0)
    p_abs.add_argument("--chunk-tokens", type=int, default=1024)
    p_abs.add_argument("--overlap-tokens", type=int, default=64)
    p_abs.add_argument("--grad-accum", type=int, default=4)
    p_abs.add_argument("--min-lr", type=float, default=1e-6)
    p_abs.add_argument("--warmup-fraction", type=float, default=0.05)
    p_abs.add_argument("--epochs", type=int, default=1)
    p_abs.add_argument("--recency-tail-fraction", type=float, default=0.3)
    p_abs.set_defaults(func=_cmd_absorb)

    p_dis = sub.add_parser("distill")
    p_dis.add_argument("--rebuild-from", default="", help="Rebuild SFT splits from an existing distilled dir without re-calling the LLM")
    p_dis.add_argument("--docs-dir", default="")
    p_dis.add_argument("--docs-only", action="store_true")
    p_dis.add_argument("--max-doc-chunks", type=int, default=0)
    p_dis.add_argument("--train-episodes", default="")
    p_dis.add_argument("--session-mode", action="store_true")
    p_dis.add_argument("--max-sessions", type=int, default=0)
    p_dis.add_argument("--max-turns-per-session", type=int, default=2)
    p_dis.add_argument("--max-transcript-turns", type=int, default=600)
    p_dis.add_argument("--max-context-turns", type=int, default=2)
    p_dis.add_argument("--max-context-chars", type=int, default=1200)
    p_dis.add_argument("--none-fraction", type=float, default=0.22)
    p_dis.add_argument("--adversarial-nones", type=int, default=-1)
    p_dis.add_argument("--val-fraction", type=float, default=0.08)
    p_dis.add_argument("--split-mode", choices=["per_card_cue", "by_card"], default="per_card_cue")
    p_dis.add_argument("--max-val-positives", type=int, default=600)
    p_dis.add_argument("--exclude-none-pattern", default="")
    p_dis.add_argument("--no-balance-context", action="store_true")
    p_dis.add_argument("--workers", type=int, default=6)
    p_dis.add_argument("--seed", type=int, default=42)
    p_dis.add_argument("--out-dir", default="")
    p_dis.add_argument("--judge-url", default=os.environ.get("LIMBIC_JUDGE_URL", ""))
    p_dis.add_argument("--judge-model", default=os.environ.get("LIMBIC_JUDGE_MODEL", ""))
    p_dis.add_argument("--judge-api-key", default=os.environ.get("LIMBIC_JUDGE_API_KEY", "not-needed"))
    p_dis.add_argument("--data-dir", default=str(default_data_dir()))
    p_dis.set_defaults(func=_cmd_distill)

    p_sft = sub.add_parser("sft")
    _add_model_args(p_sft)
    p_sft.add_argument("--dataset-dir", required=True)
    p_sft.add_argument("--run-id", default="")
    p_sft.add_argument("--out-dir", default="")
    p_sft.add_argument("--start-adapter", default="")
    p_sft.add_argument("--max-train-examples", type=int, default=0)
    p_sft.add_argument("--epochs", type=int, default=5)
    p_sft.add_argument("--eval-epochs", default="", help="Comma-separated extra epoch numbers to evaluate on held-out turns")
    p_sft.add_argument("--grad-accum", type=int, default=8)
    p_sft.add_argument("--min-lr", type=float, default=3e-6)
    p_sft.add_argument("--warmup-fraction", type=float, default=0.05)
    p_sft.add_argument("--max-seq-tokens", type=int, default=1024)
    p_sft.add_argument("--max-turns-per-session", type=int, default=2)
    p_sft.add_argument("--max-eval-turns", type=int, default=30)
    p_sft.add_argument("--seed", type=int, default=42)
    p_sft.add_argument("--no-lock", action="store_true")
    p_sft.set_defaults(func=_cmd_sft)

    p_sc = sub.add_parser("scorecard")
    p_sc.add_argument("--run", action="append", required=True, help="label=path/to/comparison.json[::field]")
    p_sc.add_argument("--eval-episodes", default="")
    p_sc.add_argument("--out-dir", default="")
    p_sc.add_argument("--judge-url", default=os.environ.get("LIMBIC_JUDGE_URL", ""))
    p_sc.add_argument("--judge-model", default=os.environ.get("LIMBIC_JUDGE_MODEL", ""))
    p_sc.add_argument("--judge-api-key", default=os.environ.get("LIMBIC_JUDGE_API_KEY", "not-needed"))
    p_sc.add_argument("--judge-workers", type=int, default=4)
    p_sc.add_argument("--data-dir", default=str(default_data_dir()))
    p_sc.set_defaults(func=_cmd_scorecard)

    p_srv = sub.add_parser("serve")
    _add_model_args(p_srv)
    p_srv.add_argument("--adapter-dir", default="")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8840)
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
