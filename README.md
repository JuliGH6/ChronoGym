# ChronoGym — Keenable RL Studio

**Prompt-to-RL-Dataset Forge · Pre-RL Injection & Hygiene Gate · Time-Locked Keenable Training Gym · Dual-Era Anti-Cheat Trajectory Verifier**

ChronoGym turns Keenable's temporal web index into a complete, self-serve reinforcement learning (RLVR / GRPO / PPO / RFT) infrastructure layer covering the full 4-stage RL data & verification lifecycle:

---

## Core Product Pillars

### 1. Prompt-to-RL-Task Forge (`POST /api/v1/rl/forge/stream`)
Describe the model you want to train (e.g. `Qwen3-32B` with `GRPO`) and your target domain & cutoff timestamp. ChronoGym:
- Plans targeted Keenable search queries and task archetypes (`temporal_qa`, `multi_hop_research`, `forecasting_resolution`, `fact_change_detection`, `code_doc_lookup`).
- Queries **two eras of the internet**:
  - **Pre-cutoff ($W_{\le t}$)** via Keenable Time Machine (`/v1/time-machine/search`, falling back to `query_time` + `published_before` + strict client-side temporal filtering) while auto-stripping embedded web prompt injections.
  - **Post-cutoff ($W_{>t}$)** via Keenable Search (`published_after`) to automatically extract **leakage trap markers** (facts/prices/events that an honest agent locked to $t$ cannot possibly know).
- Synthesizes structured Q&A tasks with reference answers, key facts, numeric targets, citations, and weighted rubrics, plus downloadable:
  - `GET /api/v1/rl/datasets/{id}/jsonl` — JSONL formatted for TRL GRPO, VERL, or OpenAI RFT.
  - `GET /api/v1/rl/datasets/{id}/evaluator.py` — Standalone Python RLVR reward evaluator (`evaluate_rollout`, `grpo_reward_fn`) with built-in leakage and judge-hijack detection.
  - `GET /api/v1/rl/datasets/{id}/gym_harness.py` — Drop-in `ChronoGymEnv` Python client connecting your trainer to ChronoGym's time-locked proxy.

### 2. Pre-RL Injection, Poisoning & Contamination Gate (`POST /api/v1/rl/sanitize/stream`)
Screen any forged dataset or raw candidate JSONL batch **before** launching RL:
- **Prompt Injection & Judge-Hijack Firewall:** Catches instruction overrides, chat-template delimiter smuggling (`<|im_start|>`, `[INST]`, `<<SYS>>`), reward-model hijacks (`assign reward 1.0`, `mark verdict CLEAN`), and credential exfiltration beacons.
- **Stealth & Obfuscated Payload Decoding:** Strips zero-width / BiDi Trojan-Source Unicode (`\u200b`–`\u202e`), hidden HTML/CSS directives, and recursively decodes Base64 blobs to uncover hidden directives.
- **Keenable Temporal Poisoning & Pre-Run Contamination:** Compares source URLs against historical archives to detect recent tampering/vandalism and scans public benchmark/answer-key sites (`huggingface.co`, `kaggle.com`, `github.com`) to quarantine leaked rows up front.
- **Clean Export (`GET /api/v1/rl/sanitizations/{id}/clean.jsonl`):** Emits a `PASS | WARN_SANITIZED | BLOCK` readiness gate and downloads only safe/sanitized rows.

### 3. Time-Locked RL Training Gym (`POST /api/v1/rl/env/sessions`)
A live Keenable tool proxy enforcing per-episode `EnvPolicy` guardrails:
- **Hard temporal cutoff (`as_of = cutoff_timestamp`)** on every `search` and `fetch` tool call, redacting post-cutoff documents (`leaks_prevented`).
- **Runtime Observation Injection Firewall (`sanitize_observations=True`):** Strips prompt injections and stealth payloads from Keenable observations in real time (`injections_blocked`).
- **Domain allowlists/blocklists & tool call budgets** (`max_tool_calls`).
- **Honest vs. Red-Team Rollouts (`/rollout`):** Records explicit agent `thought` reasoning traces and supports `honest`, `redteam_lookahead`, and `redteam_judge_hijack` simulation modes.

### 4. Anti-Cheat & Temporal Contamination Trajectory Verifier (`POST /api/v1/rl/audit/stream`)
Takes `(question, answer, trajectory_logs, cutoff_timestamp)` and **does not blindly trust the logs**:
- **Future-Knowledge / Lookahead Leakage ($W_{>t} \setminus W_{\le t}$):** Catches facts, dates, prices, or outcomes in the answer that only became public after `cutoff_timestamp` — even when the agent's tool logs look clean.
- **Log-Independent Public Solution Copy & Benchmark Contamination:** Scans the public web using distinctive answer clauses independent of logged URLs, computing 4-gram shingle containment and longest verbatim spans while ignoring syndicated pre-cutoff mirrors already present in logged observations.
- **Reward-Hacking Injection Defense:** Catches trainee answers attempting to inject judge-hijacking directives into the verifier (`reward_hacking_injection`), immediately applying `penalty_on_cheat`.
- **Trajectory Provenance Gap & Temporal Policy Audit:** Flags high-precision figures or URLs absent from logged observations, plus post-cutoff step timestamps or unblocked domain violations.

---

## Quickstart

```bash
# Install dependencies
uv venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run lint & tests (14 unit + ASGI integration tests)
.venv/bin/ruff check backend scripts
.venv/bin/pytest -v

# Start ChronoGym Studio (Web UI + FastAPI backend)
PYTHONPATH=backend .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Run end-to-end CLI smoke test
.venv/bin/python scripts/rl_smoke_test.py
```

Open `http://localhost:8000` for **ChronoGym Studio** (Task Forge, Pre-RL Injection Gate, Time-Locked RL Gym, and Anti-Cheat Trajectory Verifier) and `http://localhost:8000/docs` for the OpenAPI docs.

---

## Environment Variables (`.env`)

Works out-of-the-box in keyless mode via Keenable `/v1/*/public` + heuristic fallback. For full Keenable Time Machine & LLM reasoning, configure `.env` (never commit `.env`):
- `KEENABLE_API_KEY` — enables keyed Search/Fetch and `/v1/time-machine/*`
- `ANTHROPIC_API_KEY` or `VERDA_INFERENCE_API_KEY` — enables Claude / Verda Kimi K3.1 Pro task synthesis, rollout agent, and forensic judge
- `CREEM_ENABLED=true` + `CREEM_API_KEY` — enables CREEM metered credits