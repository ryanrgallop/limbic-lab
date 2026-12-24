# limbic-lab

Experimental associative sidecar model that runs outside a frozen main LLM and learns behavioral and task priors from verified conversation outcomes.

## Core loop

```text
Q (user turn) ──> Sidecar (small MLX model + LoRA) ──> S (short unverified hunch)
                                                          │
[recent chat + S + Q] ────────────────────────────────────┴──> Main LLM (frozen) ──> A
                                                                                      │
                                                      [tool results + user reply R] ──┘
                                                                    │
                                              Stateless Judge Gate (skip / rank / fallback)
                                                                    │
                                                Replay-mixed DPO + NLL LoRA micro-update
```

- **Main LLM stays frozen.** The sidecar only injects short text tokens `S` into context before the main LLM responds.
- **Bare first.** No RAG or external memory store is required to run the baseline experiment, making it possible to measure what associative memory small weights can hold on their own before adding any external verification store.
- **Unified training signal.** A stateless judge (stripped of the working agent's context) skips routine turns and converts clear hits or misses into `(prompt, chosen, rejected)` preference pairs:
  - **Sample ranking** when one of the sidecar's own candidate samples matches the verified outcome.
  - **Grounded fallback** when a verified outcome reveals something none of the samples covered.
- **Privacy by default.** All extracted transcripts, replay buffers, LoRA adapters, and eval reports live outside the repository under `~/.local/share/limbic-lab` (configurable via `--data-dir`).

## Usage

Install dependencies with `uv`:

```bash
uv sync
```

Extract chronological train/eval episodes from local transcripts into `~/.local/share/limbic-lab` (single source or merged chronologically across sources):

```bash
uv run limbic-lab extract \
  --antigravity-dir /path/to/brain \
  --omb-db /path/to/messages-snapshot.db \
  --max-sessions-per-source 15 \
  --max-sessions 30
```

Or ingest generic JSONL chat logs (one session per line with `{"session_id": ..., "messages": [{"role": ..., "content": ...}]}`):

```bash
uv run limbic-lab extract --source generic --input /path/to/sessions.jsonl
```

Run an offline chronological replay and before/after eval on held-out newest sessions:

```bash
uv run limbic-lab replay \
  --model mlx-community/gemma-4-e4b-it-8bit \
  --judge-url http://127.0.0.1:8001/v1 \
  --judge-model <model-id>
```

Serve the sidecar behind a local HTTP endpoint (`/hunch`, `/observe`, `/health`, `/stats`):

```bash
uv run limbic-lab serve \
  --model mlx-community/gemma-4-e4b-it-8bit \
  --judge-url http://127.0.0.1:8001/v1 \
  --judge-model <model-id>
```
