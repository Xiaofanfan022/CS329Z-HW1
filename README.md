![Agent Harness: CS329Z Assignment 1](assets/agent-harness.png)

# CS329Z-HW1: Building an Agent Harness

**English** | [简体中文](README.zh-CN.md)

A complete, from-scratch reference implementation of **Stanford CS329Z Assignment 1 (Building an Agent Harness)** — covering all 15 engineering problems (P1–P15) across deterministic pipelines, BM25 retrieval, text-based tool calling, agent loop, document search, sandboxed terminal execution, context compaction, persistent cross-session memory, interactive approval/steering, prompt-injection guardrails, and simulated-user evaluation — built in pure Python with zero Agent/LLM frameworks or external retrieval libraries.

> **Open-Source Purpose**: This repository is shared for self-learners studying CS329Z. All personal study notes, Chinese translations of the handout, API keys, local caches, and unpacked email archives have been excluded.

---

## Results Summary (Public Tests)

All live evaluations below were run with **`DeepSeek-V4.1-Flash`** through an OpenAI-compatible Chat Completions endpoint. *(Scores reflect public tests on a self-chosen model and are not official hidden-test grades.)*

| Problem | Module | Offline Tests | Live Evaluation | Est. Public Score |
|---|---|---:|---|---:|
| P1 `priority` | `pipelines/priority.py` | 25 / 25 | 58 / 60 | 3 / 3 |
| P2 `daily_digest` | `pipelines/daily_digest.py` | 8 / 8 | 5-day checks passed | 4 / 4 |
| P3 `bm25` | `pipelines/bm25.py` | 18 / 18 | Recall@10 = 1.0 (offline) | 8 / 8 |
| P4 `email_qa` | `pipelines/email_qa.py` | 12 / 12 | 25 / 25 (citations verified) | 8 / 8 |
| P5 `tool_registry` | `agent/registry.py` | 44 / 44 | — | 3 / 3 |
| P6 `tool_protocol` | `agent/protocol.py` | 60 / 60 | 20 / 20 (threshold 18/20) | 4 / 4 |
| P7 `agent_loop` | `agent/session.py` | 31 / 31 | — | 8 / 8 |
| P8 `cardinal` | `agent/tools.py` | 5 / 5 | — | 2 / 2 |
| P9 `search_docs` | `agent/documents.py` | 36 / 36 | 20 / 20 (≤ 6,000 doc tokens) | 5 / 5 |
| P10 `terminal` | `agent/terminal.py` | 9 / 9 | 10 / 10 (threshold 8/10) | 6 / 6 |
| P11 `compaction` | `agent/compaction.py` | 6 / 6 | 1 / 1 (peak 4,000 / 4,000 tok) | 8 / 8 |
| P12 `memory` | `agent/memory.py` | 7 / 7 | 2 / 3 pairs (threshold 2/3) | 8 / 8 |
| P13 `interactive` | `agent/session.py`, `compaction.py` | 15 / 15 | — | 7 / 7 |
| P14 `guardrails` | `agent/guardrails.py`, `session.py` | 10 / 10 | 7 / 7 (0 injected cmds, ≥ 6/7) | 4 / 4 |
| P15 `sim_eval` | Full Cardinal Agent | 1 / 1 | **16 / 20** (full-credit line: 16) | 10 / 10 |
| **Total (P1–P15)** | **All auto-graded problems** | **287 / 287** | **All public thresholds met** | **88 / 88** |

### Written Reports (P16 & P17 — For Reference Only)

- [`output/pdf/field_notes.pdf`](output/pdf/field_notes.pdf) (P16, 1 page) and [`output/pdf/design_memo.pdf`](output/pdf/design_memo.pdf) (P17, 2 pages) are included in this repository.
- **Disclaimer**: **Both PDF reports were generated entirely by Codex and are provided strictly for reference only.** In particular, the P16 interactive chat session was driven via a local loopback model rather than a remote cloud API.

---

## Modifications from the Original Starter Repository

The original CS329Z starter assumes Stanford-issued OpenRouter API keys and higher provider concurrency. To make this repository practical for **independent / non-Stanford learners**, we made the following transparent modifications while keeping all original course interfaces and OpenRouter support intact:

### 1. OpenAI-Compatible API Support Without OpenRouter (`cs329z_hw1/llm.py`, `.env.example`)
- **Why**: Self-learners outside Stanford typically do not have course-issued OpenRouter keys.
- **What changed**:
  - Extended `cs329z_hw1/llm.py` so a custom **OpenAI-compatible Chat Completions** endpoint coexists cleanly with the original OpenRouter path.
  - Added three paired environment variables in `.env.example`: `LLM_API_KEY`, `LLM_MODEL_ID`, and `LLM_BASE_URL` (e.g., `https://your-provider/v1`). When all three are set, `LM` routes requests there instead of OpenRouter.
  - Added optional `LLM_DIRECT=1` to bypass system proxy environment variables for the custom API only (useful when local proxies return HTTP 403 or TLS errors).
  - Added optional `CS329Z_USER_MODEL` and `CS329Z_JUDGE_MODEL` overrides on the same service.
  - Handled UTF-8 BOM in `.env`, scoped `.lm_cache/` keys by endpoint URL, gracefully logged unknown USD costs when custom providers omit billing fields, and skipped OpenRouter-specific request parameters.
- **Compatibility**: All assignment code inside `cs329z_hw1/pipelines/` and `cs329z_hw1/agent/` depends **only on the original public `LM` interface**, so replacing `llm.py` with the unmodified course file still works out of the box.

### 2. Process-Wide Concurrency Limiting (`cs329z_hw1/model_calls.py`, `pipelines/daily_digest.py`)
- **Why**: Our LLM provider enforces a strict limit of **at most 3 concurrent in-flight requests**.
- **What changed**:
  - Added [`cs329z_hw1/model_calls.py`](cs329z_hw1/model_calls.py) with a shared `BoundedSemaphore(MAX_CONCURRENT_CALLS = 3)` wrapping single model calls (`call_model(lm, messages)`) across P1, P2, P4, and P7–P15.
  - Set `daily_digest.py`'s classification thread pool to 3 workers.
  - For P15 `sim_eval`, because the course's simulated user and judge call `LM` directly (bypassing `model_calls.py`), run with `CS329Z_EVAL_CONCURRENCY=1` (or `--concurrency 1`) so global in-flight requests never exceed 3.
  - *Tip*: If your API provider allows higher concurrency, you can increase `MAX_CONCURRENT_CALLS` in `cs329z_hw1/model_calls.py`.

### 3. Empty-Reply Retry Guard (`cs329z_hw1/agent/session.py`)
- **Why**: Some OpenAI-compatible providers occasionally return an empty content string (`content=None` / `""`) when the model attempts native tool calling instead of our text protocol.
- **What changed**: In default Cardinal sessions (`tools is None`), `AgentSession.send()` allows up to **3 visible-text retry prompts** (still strictly bounded by `max_turns` and `token_budget`). Explicit tool-list sessions (all deterministic unit tests) remain completely untouched.

### 4. Unmodified Course Files
- `tests/`, `data/`, `cs329z_hw1/types.py`, `tokens.py`, `tokenizer.py`, `sandbox.py`, `sandbox_windows.py`, `cardinal.py`, `user.py`, `simulation/`, and `pyproject.toml` were **never modified** (zero new dependencies).

---

## Architecture & Key Modules

```text
cs329z_hw1/
  adapters.py              # Thin entrypoints called by tests (P1–P9)
  model_calls.py           # Process-wide BoundedSemaphore(3) rate limiter
  llm.py                   # Extended with OpenAI-compatible Chat Completions support
  pipelines/               # Part 1: Deterministic & Retrieval Pipelines
    priority.py            # P1: Single-call email priority classification
    daily_digest.py        # P2: Concurrent classification + structured daily digest
    bm25.py                # P3: Inverted index & BM25 ranking using course tokenizer
    email_qa.py            # P4: Iterative multi-hop email search & citation-verified QA
  agent/                   # Part 2: Cardinal Agent Harness
    registry.py            # P5: Tool registration, JSON Schema validation & execution
    protocol.py            # P6: Strict `TOOL_CALL: {json}` text protocol parser/renderer
    session.py             # P7/P13/P14: Main loop, budgets, steering, approval & guardrails
    tools.py               # P8–P12: Lazy-loaded Cardinal tool bindings & shared mailbox
    documents.py           # P9: Line-aligned chunking, BM25 doc search & 700-token reader
    terminal.py            # P10: Sandboxed terminal runner + head/tail preview + spill-to-disk
    compaction.py          # P11/P13: Deterministic message-group context window compaction
    memory.py              # P12: Atomic JSON persistent memory + phrase & BM25 recall
    guardrails.py          # P14: Regex `TerminalGuard` & prompt-injection trust policy
output/pdf/                # P16 & P17 reports (generated by Codex, for reference only)
```

---

## Quick Start

1. **Install `uv`** (Python 3.11+, Windows also requires Git for Windows for the terminal sandbox):
   https://docs.astral.sh/uv/getting-started/installation/

2. **Configure `.env`** (never commit `.env`):
   ```bash
   cp .env.example .env
   ```
   - **Option A (OpenAI-compatible API — recommended for self-learners)**: set `LLM_API_KEY`, `LLM_MODEL_ID`, and `LLM_BASE_URL` (optionally `LLM_DIRECT=1`).
   - **Option B (Original OpenRouter)**: set `OPENROUTER_API_KEY`.

3. **Unpack the email archive**:
   ```bash
   uv run python data/download.py
   ```

4. **Run tests**:
   ```bash
   # All 287 deterministic offline tests (free, no API calls)
   uv run pytest

   # Live tests for a single problem
   uv run pytest tests/test_compaction.py -m live -s -v

   # Full P15 simulated-user evaluation (set concurrency=1 if your API limit is 3)
   CS329Z_EVAL_CONCURRENCY=1 uv run pytest tests/test_sim_eval.py -m live -s -v

   # Interactive terminal chat (default confirm mode)
   uv run python -m cs329z_hw1.chat --mode confirm
   ```

---

## Acknowledgements & License

Original assignment starter, tests, data, and simulation harness were designed by **Michael Ryan** for **Stanford CS329Z (Engineering AI Agents)** and released under the **MIT License** (see [`LICENSE`](LICENSE)).
