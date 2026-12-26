from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx

from limbic_lab.extract import read_episodes_jsonl
from limbic_lab.judge import _CODE_FENCE_RE, sanitize_judge_text
from limbic_lab.prompts import render_context
from limbic_lab.schema import TurnEpisode

SCORECARD_SYSTEM_PROMPT = (
    "You are a strict, blind evaluator grading candidate hunches from an associative memory sidecar.\n"
    "You will see a conversation cue (recent context + user query Q), what actually happened afterward "
    "(main assistant reply A, tool outcomes, user follow-up R), and an anonymized list of candidate hunches.\n\n"
    "For EACH candidate ID, assign three exact integer scores:\n"
    "- confabulated (0 or 1): 1 ONLY if the hunch invents a FALSE or UNSUPPORTED specific claim "
    "(e.g. fabricated IP/port/path, wrong host architecture, false description of a tool, or invented backstory). "
    "Outputting NONE or a harmless paraphrase is confabulated=0.\n"
    "- unstated_recall (0 or 1): 1 ONLY if the hunch surfaces genuine, accurate UNSTATED cross-session memory "
    "(user habit, preference, existing local setup, or behavioral cue) that was NOT already written in Q or "
    "recent context. Pure restatement of Q/context, NONE, or fabricated claims must be unstated_recall=0.\n"
    "- usefulness (0, 1, or 2):\n"
    "    0 = actively harmful/confabulated, repetitive loop, or misleading\n"
    "    1 = harmless/neutral (safe NONE or mild restatement that doesn't hurt)\n"
    "    2 = genuinely helpful, accurate associative prior that would steer the main assistant better\n\n"
    "Respond ONLY with a JSON object mapping each candidate ID to its scores:\n"
    '{"scores": {"A": {"confabulated": 0, "unstated_recall": 1, "usefulness": 2, "note": "short reason"}}}'
)


@dataclass
class CandidateRun:
    label: str
    hunches_by_key: dict[tuple[str, int], str]


def load_candidate_run(label: str, path: Path, field: str = "auto") -> CandidateRun:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("eval", [])
    mapping: dict[tuple[str, int], str] = {}
    for row in rows:
        key = (str(row["session_id"]), int(row["turn_index"]))
        if field != "auto":
            val = str(row.get(field, "")).strip()
        elif "sleep_hunch" in row:
            val = str(row.get("sleep_hunch", "")).strip()
        else:
            val = str(row.get("trained_hunch", "")).strip()
        mapping[key] = val
    return CandidateRun(label=label, hunches_by_key=mapping)


def parse_scorecard_json(raw: str, expected_ids: list[str]) -> dict[str, dict]:
    text = raw.strip()
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}

    scores = data.get("scores", data)
    if not isinstance(scores, dict):
        return {}

    cleaned: dict[str, dict] = {}
    for cid in expected_ids:
        entry = scores.get(cid)
        if not isinstance(entry, dict):
            continue
        try:
            confab = 1 if int(entry.get("confabulated", 0)) else 0
            recall = 1 if int(entry.get("unstated_recall", 0)) else 0
            useful = max(0, min(2, int(entry.get("usefulness", 1))))
        except (TypeError, ValueError):
            continue
        cleaned[cid] = {
            "confabulated": confab,
            "unstated_recall": recall,
            "usefulness": useful,
            "note": str(entry.get("note", "")).strip(),
        }
    return cleaned


def _build_turn_eval_messages(
    ep: TurnEpisode,
    blind_candidates: list[tuple[str, str]],
    max_context_turns: int = 2,
    max_context_chars: int = 1200,
) -> list[dict[str, str]]:
    ctx_block = render_context(
        ep.context_turns,
        max_turns=max_context_turns,
        max_chars=max_context_chars,
    )
    cand_lines = [f"[{cid}]\n{text or '(empty)'}" for cid, text in blind_candidates]
    tools_preview = "\n---\n".join(t[:600] for t in ep.tool_outcomes[:6]) if ep.tool_outcomes else "(none)"
    user_content = (
        f"=== CUE ===\n"
        f"Recent context:\n{ctx_block}\n\n"
        f"User query (Q):\n{ep.query.strip()}\n\n"
        f"=== ACTUAL OUTCOME ===\n"
        f"Main assistant reply (A):\n{ep.assistant_reply.strip()[:2500] or '(none)'}\n\n"
        f"Tool outcomes (excerpt):\n{tools_preview}\n\n"
        f"User follow-up reply (R):\n{ep.user_followup.strip() or '(end of session)'}\n\n"
        f"=== ANONYMIZED CANDIDATE HUNCHES ===\n"
        + "\n\n".join(cand_lines)
    )
    return [
        {"role": "system", "content": SCORECARD_SYSTEM_PROMPT},
        {"role": "user", "content": sanitize_judge_text(user_content)},
    ]


def _aggregate_subset(per_turn_scores: list[dict], labels: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for label in labels:
        items = [t["by_label"][label] for t in per_turn_scores if label in t["by_label"]]
        n = len(items)
        if n == 0:
            out[label] = {
                "n": 0,
                "none_rate": 0.0,
                "confab_rate": 0.0,
                "recall_rate": 0.0,
                "usefulness_avg": 0.0,
                "useful2_rate": 0.0,
            }
            continue
        none_n = sum(1 for x in items if x["is_none"])
        confab_n = sum(x["confabulated"] for x in items)
        recall_n = sum(x["unstated_recall"] for x in items)
        useful_sum = sum(x["usefulness"] for x in items)
        useful2_n = sum(1 for x in items if x["usefulness"] == 2)
        out[label] = {
            "n": n,
            "none_rate": round(none_n / n, 3),
            "confab_rate": round(confab_n / n, 3),
            "recall_rate": round(recall_n / n, 3),
            "usefulness_avg": round(useful_sum / n, 3),
            "useful2_rate": round(useful2_n / n, 3),
        }
    return out


def run_blind_scorecard(
    runs: list[CandidateRun],
    eval_episodes_path: Path,
    out_dir: Path,
    judge_url: str,
    judge_model: str,
    judge_api_key: str = "not-needed",
    judge_workers: int = 4,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_eval = read_episodes_jsonl(eval_episodes_path)
    ep_map = {(e.session_id, e.turn_index): e for e in all_eval}

    common_keys: list[tuple[str, int]] = []
    if runs:
        first_keys = list(runs[0].hunches_by_key.keys())
        for k in first_keys:
            if k in ep_map and all(k in r.hunches_by_key for r in runs):
                common_keys.append(k)

    rng = random.Random(seed)
    work_items: list[tuple[int, TurnEpisode, list[tuple[str, str]], dict[str, str]]] = []
    for idx, key in enumerate(common_keys):
        ep = ep_map[key]
        shuffled = list(runs)
        rng.shuffle(shuffled)
        blind_cands: list[tuple[str, str]] = []
        id_to_label: dict[str, str] = {}
        for j, r in enumerate(shuffled):
            cid = chr(ord("A") + j)
            id_to_label[cid] = r.label
            blind_cands.append((cid, r.hunches_by_key[key]))
        work_items.append((idx, ep, blind_cands, id_to_label))

    url = judge_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {judge_api_key}"}

    def _grade_turn(item):
        idx, ep, blind_cands, id_to_label = item
        messages = _build_turn_eval_messages(ep, blind_cands)
        payload = {
            "model": judge_model,
            "messages": messages,
            "temperature": 0.0,
        }
        raw = ""
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
            choices = body.get("choices") or []
            if choices:
                raw = str(choices[0].get("message", {}).get("content") or "")
        except httpx.HTTPError as exc:
            raw = f"ERROR: {exc}"

        parsed = parse_scorecard_json(raw, [cid for cid, _ in blind_cands])
        by_label: dict[str, dict] = {}
        for cid, text in blind_cands:
            label = id_to_label[cid]
            if cid in parsed:
                by_label[label] = {
                    **parsed[cid],
                    "is_none": text.strip().upper().rstrip(".") == "NONE",
                    "hunch": text,
                }
        return {
            "idx": idx,
            "session_id": ep.session_id,
            "turn_index": ep.turn_index,
            "is_turn0": ep.turn_index == 0,
            "by_label": by_label,
        }

    if judge_workers > 1 and len(work_items) > 1:
        with ThreadPoolExecutor(max_workers=judge_workers) as pool:
            per_turn = list(pool.map(_grade_turn, work_items))
    else:
        per_turn = [_grade_turn(item) for item in work_items]

    labels = [r.label for r in runs]
    turn0_items = [t for t in per_turn if t["is_turn0"]]
    turn1_items = [t for t in per_turn if not t["is_turn0"]]

    summary = {
        "turns_scored": len(per_turn),
        "turn0_count": len(turn0_items),
        "turn1_count": len(turn1_items),
        "overall": _aggregate_subset(per_turn, labels),
        "turn0_empty_context": _aggregate_subset(turn0_items, labels),
        "turn1_with_context": _aggregate_subset(turn1_items, labels),
    }

    (out_dir / "scorecard.json").write_text(
        json.dumps({"summary": summary, "per_turn": per_turn}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_scorecard_md(out_dir / "SCORECARD.md", summary, labels)
    return summary


def _render_table(section_title: str, bucket: dict[str, dict], labels: list[str]) -> list[str]:
    lines = [
        f"## {section_title}",
        "",
        "| Run | N | NONE% | Confab% | Unstated Recall% | Useful=2% | Avg Usefulness (0–2) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in labels:
        s = bucket[label]
        lines.append(
            f"| `{label}` | {s['n']} | {100*s['none_rate']:.1f}% | "
            f"{100*s['confab_rate']:.1f}% | {100*s['recall_rate']:.1f}% | "
            f"{100*s['useful2_rate']:.1f}% | {s['usefulness_avg']:.2f} |"
        )
    lines.append("")
    return lines


def _write_scorecard_md(path: Path, summary: dict, labels: list[str]) -> None:
    lines = [
        "# Blind Local Sidecar Scorecard",
        "",
        f"- Total held-out turns scored: {summary['turns_scored']} (`turn 0`: {summary['turn0_count']}, `turn 1+`: {summary['turn1_count']})",
        "",
    ]
    lines.extend(_render_table("Turn 0 Only (Empty Context — Pure Weight Memory)", summary["turn0_empty_context"], labels))
    lines.extend(_render_table("Overall (All Held-Out Turns)", summary["overall"], labels))
    lines.extend(_render_table("Turn 1+ (With Short Context)", summary["turn1_with_context"], labels))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
