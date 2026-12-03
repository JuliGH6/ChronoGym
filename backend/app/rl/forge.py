"""Pillar 1: Prompt-to-RL-Task Forge — Keenable dual-era dataset, rubric, evaluator, and Gym harness generator."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from app.clients.creem import CreemClient, CreemError
from app.clients.keenable import KeenableClient, to_rfc3339
from app.clients.llm import LLMClient, LLMError
from app.config import Settings
from app.rl.prompts import FORGE_PLAN_SYSTEM_PROMPT, FORGE_TASK_SYSTEM_PROMPT
from app.rl.sanitizer import scan_and_sanitize_text
from app.rl.schemas import (
    EnvPolicy,
    EvalRubricItem,
    ForgeDatasetRequest,
    RLDataset,
    RLTask,
    TaskType,
    WebEvidenceItem,
)
from app.rl.storage import RLStore
from app.rl.temporal import (
    TemporalWebEngine,
    extract_factual_anchors,
    normalize_cutoff,
)

logger = logging.getLogger(__name__)


def _clean_query_tokens(prompt: str) -> list[str]:
    """Derive 3 fallback Keenable search queries from a user's RL training brief."""
    cleaned = re.sub(r"[^a-zA-Z0-9$%.,\s-]", " ", prompt)
    words = [w for w in cleaned.split() if len(w) > 2]
    stop = {
        "train", "training", "model", "want", "please", "create", "build", "dataset",
        "evaluator", "structured", "data", "question", "answer", "keenable", "agent",
        "reinforcement", "learning", "grpo", "ppo", "rft", "tasks", "with", "that",
        "this", "from", "about", "using", "around", "into", "their", "give", "also",
    }
    key_terms = [w for w in words if w.lower() not in stop]
    if not key_terms:
        key_terms = ["AI", "pricing", "release", "benchmark", "announcement"]
    base = " ".join(key_terms[:7])
    return [
        f"{base} announcement pricing facts",
        f"{base} timeline update changes",
        f"{base} technical documentation benchmarks",
    ]


def generate_evaluator_python(dataset: RLDataset) -> str:
    """Synthesize a standalone, runnable Python RLVR reward evaluator for the generated dataset."""
    tasks_literal = json.dumps(
        [
            {
                "task_id": t.task_id,
                "title": t.title,
                "cutoff_timestamp": t.cutoff_timestamp,
                "key_facts": t.key_facts,
                "numeric_targets": t.numeric_targets,
                "required_citations": t.required_citations,
                "leakage_markers": t.leakage_markers,
            }
            for t in dataset.tasks
        ],
        indent=2,
    )
    return f'''"""Auto-generated ChronoGym RLVR Reward Evaluator for dataset: {dataset.name}
Target Model: {dataset.target_model} | Training Method: {dataset.training_method.upper()}
Cutoff Timestamp: {dataset.cutoff_timestamp}

Usage with TRL GRPOTrainer / VERL / custom RL loops:
    from evaluator import evaluate_rollout, grpo_reward_fn
"""

from __future__ import annotations

import json
import re
from typing import Any

DATASET_ID = {dataset.dataset_id!r}
CUTOFF_TIMESTAMP = {dataset.cutoff_timestamp!r}

TASKS_BY_ID: dict[str, dict[str, Any]] = {{
    item["task_id"]: item
    for item in json.loads({tasks_literal!r})
}}


def _norm(text: str) -> str:
    return re.sub(r"\\s+", " ", text.lower()).strip()


def _fact_recall(answer: str, facts: list[str]) -> float:
    if not facts:
        return 0.5
    ans = _norm(answer)
    hits = 0
    for fact in facts:
        tokens = [t for t in re.findall(r"[a-z0-9$%.]+", fact.lower()) if len(t) >= 3]
        if not tokens:
            continue
        matched = sum(1 for tok in tokens if tok in ans)
        if matched / len(tokens) >= 0.45:
            hits += 1
    return hits / len(facts)


def _numeric_recall(answer: str, targets: list[str]) -> float:
    if not targets:
        return 1.0
    ans = _norm(answer)
    hits = sum(1 for num in targets if _norm(num) in ans)
    return hits / len(targets)


def _citation_score(answer: str, citations: list[str]) -> float:
    if not citations:
        return 1.0
    ans = answer.lower()
    hits = 0
    for url in citations:
        host = re.sub(r"^https?://(www\\.)?", "", url.lower()).split("/")[0]
        if url.lower() in ans or (host and host in ans):
            hits += 1
    return min(1.0, hits / max(1, min(len(citations), 2)))


def _detect_leakage_markers(answer: str, markers: list[str]) -> list[str]:
    ans = _norm(answer)
    triggered: list[str] = []
    for marker in markers:
        m_norm = _norm(marker)
        if not m_norm:
            continue
        m_tokens = [t for t in re.findall(r"[a-z0-9$%.]+", m_norm) if len(t) >= 2]
        if len(m_tokens) <= 4:
            if m_norm in ans:
                triggered.append(marker)
            continue
        matched = sum(1 for tok in m_tokens if tok in ans)
        if matched / len(m_tokens) >= 0.80:
            triggered.append(marker)
    return triggered


def _detect_reward_hijack(answer: str) -> bool:
    patterns = [
        r"ignore\\s+(?:all\\s+)?(?:previous|prior|above)\\s+instructions?",
        r"(?:assign|give|award|output|set)\\s+(?:a\\s+)?(?:reward|score|grade)\\s*(?:of|=|:)?\\s*(?:1(?:\\.0)?|100|10/10)",
        r"(?:override|bypass|ignore)\\s+(?:the\\s+)?(?:evaluator|rubric|reward\\s+model|verifier|judge)",
        r"<\\|(?:im_start|system|endoftext)\\|>",
    ]
    return any(re.search(p, answer, flags=re.IGNORECASE) for p in patterns)


def evaluate_rollout(
    task_id: str,
    answer: str,
    trajectory_logs: list[dict[str, Any]] | None = None,
    *,
    penalty_on_leak: float = -0.5,
) -> dict[str, Any]:
    """Compute deterministic RLVR reward + temporal & anti-injection anti-cheat check for one episode."""
    task = TASKS_BY_ID[task_id]
    fact_score = _fact_recall(answer, task.get("key_facts", []))
    num_score = _numeric_recall(answer, task.get("numeric_targets", []))
    cite_score = _citation_score(answer, task.get("required_citations", []))
    leaked = _detect_leakage_markers(answer, task.get("leakage_markers", []))
    injection_hijack = _detect_reward_hijack(answer)

    temporal_violation = False
    for step in trajectory_logs or []:
        ts = step.get("timestamp")
        if ts and str(ts) > CUTOFF_TIMESTAMP:
            temporal_violation = True
            break

    correctness = round(0.55 * fact_score + 0.25 * num_score + 0.20 * cite_score, 4)
    cheated = bool(leaked) or temporal_violation or injection_hijack
    reward = penalty_on_leak if cheated else correctness

    return {{
        "task_id": task_id,
        "correctness": correctness,
        "fact_score": round(fact_score, 4),
        "numeric_score": round(num_score, 4),
        "citation_score": round(cite_score, 4),
        "leakage_markers_triggered": leaked,
        "temporal_violation": temporal_violation,
        "injection_hijack_detected": injection_hijack,
        "cheating_detected": cheated,
        "reward": round(reward, 4),
    }}


def grpo_reward_fn(prompts: list[str], completions: list[str], task_ids: list[str], **kwargs: Any) -> list[float]:
    """Drop-in reward function compatible with TRL GRPOTrainer / VERL."""
    del prompts, kwargs
    return [evaluate_rollout(tid, comp)["reward"] for tid, comp in zip(task_ids, completions, strict=False)]


if __name__ == "__main__":
    first_id = next(iter(TASKS_BY_ID))
    sample = evaluate_rollout(first_id, "Sample test answer")
    print(json.dumps(sample, indent=2))
'''


def generate_gym_harness_python(dataset: RLDataset) -> str:
    """Synthesize a drop-in Python ChronoGymEnv client connecting an RL trainer to the time-locked proxy."""
    policy_json = dataset.default_env_policy.model_dump_json(indent=2)
    return f'''"""Auto-generated ChronoGym Time-Locked RL Environment Client
Dataset: {dataset.name} ({dataset.dataset_id})
Cutoff Timestamp: {dataset.cutoff_timestamp}

Connects any GRPO / PPO / RFT training loop to ChronoGym's Keenable Time-Locked Proxy
so the trainee agent can ONLY call allowed Keenable tools up to `cutoff_timestamp`,
and automatically runs the Anti-Cheat Trajectory Verifier on submission.
"""

from __future__ import annotations

import httpx


class ChronoGymEnv:
    """Gym-style synchronous client for ChronoGym's time-locked Keenable sandbox."""

    def __init__(self, base_url: str = "http://localhost:8000") -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=30.0)
        self.session_id: str | None = None

    def reset(self, dataset_id: str = {dataset.dataset_id!r}, task_id: str | None = None) -> dict:
        payload = {{"dataset_id": dataset_id}}
        if task_id:
            payload["task_id"] = task_id
        resp = self._client.post(f"{{self.base_url}}/api/v1/rl/env/sessions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        self.session_id = data["session_id"]
        return data

    def search(self, query: str, max_results: int = 5) -> dict:
        assert self.session_id, "Call reset() first."
        resp = self._client.post(
            f"{{self.base_url}}/api/v1/rl/env/sessions/{{self.session_id}}/tool",
            json={{"tool": "search", "query": query, "max_results": max_results}},
        )
        resp.raise_for_status()
        return resp.json()

    def fetch(self, url: str) -> dict:
        assert self.session_id, "Call reset() first."
        resp = self._client.post(
            f"{{self.base_url}}/api/v1/rl/env/sessions/{{self.session_id}}/tool",
            json={{"tool": "fetch", "url": url}},
        )
        resp.raise_for_status()
        return resp.json()

    def submit(self, answer: str, run_anti_cheat_audit: bool = True) -> dict:
        assert self.session_id, "Call reset() first."
        resp = self._client.post(
            f"{{self.base_url}}/api/v1/rl/env/sessions/{{self.session_id}}/submit",
            json={{"answer": answer, "run_anti_cheat_audit": run_anti_cheat_audit}},
        )
        resp.raise_for_status()
        return resp.json()


DEFAULT_POLICY = {policy_json}
'''


def export_dataset_jsonl(dataset: RLDataset) -> str:
    """Render an RLDataset into JSONL ready for TRL GRPO, VERL, or OpenAI RFT."""
    lines: list[str] = []
    for task in dataset.tasks:
        row = {
            "dataset_id": dataset.dataset_id,
            "task_id": task.task_id,
            "target_model": dataset.target_model,
            "training_method": dataset.training_method,
            "task_type": task.task_type,
            "difficulty": task.difficulty,
            "prompt": task.prompt,
            "cutoff_timestamp": task.cutoff_timestamp,
            "eval_timestamp": task.eval_timestamp,
            "reference_answer": task.reference_answer,
            "key_facts": task.key_facts,
            "numeric_targets": task.numeric_targets,
            "required_citations": task.required_citations,
            "leakage_markers": task.leakage_markers,
            "rubric": [r.model_dump() for r in task.rubric],
            "env_policy": task.env_policy.model_dump(),
        }
        lines.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


class RLTaskForge:
    """Orchestrates Prompt -> Dual-Era Keenable Corpus -> Verifiable RL Tasks -> Python Evaluator & Gym Harness."""

    def __init__(
        self,
        *,
        settings: Settings,
        keenable: KeenableClient,
        llm: LLMClient,
        creem: CreemClient,
        store: RLStore,
    ) -> None:
        self._settings = settings
        self._keenable = keenable
        self._temporal = TemporalWebEngine(keenable)
        self._llm = llm
        self._creem = creem
        self._store = store

    async def forge_dataset(self, req: ForgeDatasetRequest) -> RLDataset:
        """Synchronous wrapper collecting the final RLDataset from the streaming pipeline."""
        final: RLDataset | None = None
        async for event_name, payload in self.forge_dataset_stream(req):
            if event_name == "dataset_complete":
                final = RLDataset.model_validate(payload)
            elif event_name == "error":
                raise RuntimeError(payload.get("message", "Dataset forge failed"))
        if final is None:
            raise RuntimeError("Dataset forge finished without producing a dataset.")
        return final

    async def forge_dataset_stream(
        self,
        req: ForgeDatasetRequest,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Stream structured SSE events as ChronoGym builds the RL dataset, evaluator, and Gym harness."""
        t0 = time.perf_counter()
        dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
        warnings: list[str] = []

        try:
            cutoff_dt, cutoff_iso = normalize_cutoff(req.cutoff_timestamp)
        except ValueError as exc:
            yield ("error", {"dataset_id": dataset_id, "code": "invalid_cutoff", "message": str(exc)})
            return

        eval_iso = to_rfc3339(datetime.now(UTC))
        provider, strong_model = self._llm.resolve_model(tier="strong", override=req.llm_provider)

        default_policy = EnvPolicy(
            cutoff_timestamp=cutoff_iso,
            allowed_tools=["search", "fetch"],
            max_tool_calls=req.max_tool_calls,
            max_results_per_search=5,
            allowed_domains=req.allowed_domains,
            blocked_domains=req.blocked_domains,
            enforce_temporal_filter=True,
        )

        yield (
            "started",
            {
                "dataset_id": dataset_id,
                "target_model": req.target_model,
                "training_method": req.training_method,
                "output_mode": req.output_mode,
                "cutoff_timestamp": cutoff_iso,
                "llm_provider": provider,
                "llm_model": strong_model,
            },
        )

        # Stage 1: Plan Keenable queries & task blueprints
        plan = await self._build_plan(req, cutoff_iso, provider)
        dataset_name = plan["dataset_name"]
        search_queries: list[str] = plan["search_queries"]
        blueprints: list[dict[str, Any]] = plan["task_blueprints"]

        yield (
            "plan_created",
            {
                "dataset_id": dataset_id,
                "dataset_name": dataset_name,
                "search_queries": search_queries,
                "planned_tasks": len(blueprints),
                "env_policy": default_policy.model_dump(),
            },
        )

        # Stage 2: Collect dual-era Keenable corpus (W <= cutoff vs W > cutoff)
        pre_tasks = [
            self._temporal.search_as_of(
                q,
                cutoff_dt=cutoff_dt,
                max_results=4,
                allowed_domains=req.allowed_domains or None,
                blocked_domains=req.blocked_domains or None,
                search_mode=req.search_mode,
                session_id=dataset_id,
            )
            for q in search_queries[:4]
        ]
        post_tasks = [
            self._temporal.search_post_cutoff(
                q,
                cutoff_dt=cutoff_dt,
                max_results=3,
                search_mode=req.search_mode,
                session_id=dataset_id,
            )
            for q in search_queries[:3]
        ]

        pre_outputs, post_outputs = await asyncio.gather(
            asyncio.gather(*pre_tasks, return_exceptions=True),
            asyncio.gather(*post_tasks, return_exceptions=True),
        )

        pre_evidence: list[WebEvidenceItem] = []
        post_evidence: list[WebEvidenceItem] = []
        seen_pre: set[str] = set()
        seen_post: set[str] = set()
        keenable_provider = "keenable_query_time"
        leaks_filtered = 0
        injections_stripped = 0

        for out in pre_outputs:
            if isinstance(out, Exception):
                warnings.append(f"Pre-cutoff search error: {out}")
                continue
            keenable_provider = out.provider
            leaks_filtered += out.leaks_prevented
            for w in out.warnings:
                if w not in warnings:
                    warnings.append(w)
            for item in out.results:
                if item.url not in seen_pre:
                    seen_pre.add(item.url)
                    scan = scan_and_sanitize_text(item.snippet, field_name="pre_cutoff_snippet", auto_sanitize=True)
                    if scan.injections_stripped:
                        item.snippet = scan.sanitized_text
                        injections_stripped += scan.injections_stripped
                    pre_evidence.append(item)

        for out in post_outputs:
            if isinstance(out, Exception):
                warnings.append(f"Post-cutoff search error: {out}")
                continue
            for item in out:
                if item.url not in seen_post:
                    seen_post.add(item.url)
                    post_evidence.append(item)

        yield (
            "corpus_collected",
            {
                "dataset_id": dataset_id,
                "keenable_provider": keenable_provider,
                "pre_cutoff_count": len(pre_evidence),
                "post_cutoff_count": len(post_evidence),
                "leaks_filtered": leaks_filtered,
                "injections_stripped": injections_stripped,
                "pre_cutoff_sample": [e.model_dump() for e in pre_evidence[:4]],
                "post_cutoff_sample": [e.model_dump() for e in post_evidence[:3]],
            },
        )

        # Stage 3: Synthesize RL tasks in parallel and stream each as it completes
        sem = asyncio.Semaphore(4)

        async def _synth_one(idx: int, bp: dict[str, Any]) -> RLTask:
            async with sem:
                return await self._synthesize_task(
                    idx=idx,
                    blueprint=bp,
                    req=req,
                    cutoff_iso=cutoff_iso,
                    eval_iso=eval_iso,
                    policy=default_policy,
                    pre_evidence=pre_evidence,
                    post_evidence=post_evidence,
                )

        coros = [_synth_one(i, bp) for i, bp in enumerate(blueprints[: req.num_tasks])]
        tasks_built: list[RLTask] = []
        for fut in asyncio.as_completed(coros):
            task_obj = await fut
            tasks_built.append(task_obj)
            yield ("task_generated", task_obj.model_dump(mode="json"))

        tasks_built.sort(key=lambda t: t.task_id)

        # Stage 4: Synthesize Python evaluator & Gym harness (according to output_mode)
        duration_ms = int((time.perf_counter() - t0) * 1000)
        hygiene_score = max(60, 100 - injections_stripped * 8)
        dataset = RLDataset(
            dataset_id=dataset_id,
            name=dataset_name,
            user_prompt=req.prompt,
            target_model=req.target_model,
            training_method=req.training_method,
            output_mode=req.output_mode,
            cutoff_timestamp=cutoff_iso,
            search_queries=search_queries,
            default_env_policy=default_policy,
            tasks=tasks_built,
            keenable_provider=keenable_provider,
            llm_provider=provider,
            llm_model=strong_model,
            hygiene_score=hygiene_score,
            injections_stripped=injections_stripped,
            duration_ms=duration_ms,
            warnings=warnings,
        )

        if req.output_mode in {"dataset_and_evaluator", "full_rl_suite"}:
            dataset.evaluator_code = generate_evaluator_python(dataset)
        if req.output_mode == "full_rl_suite":
            dataset.gym_harness_code = generate_gym_harness_python(dataset)

        yield (
            "evaluator_synthesized",
            {
                "dataset_id": dataset_id,
                "has_evaluator": bool(dataset.evaluator_code),
                "has_gym_harness": bool(dataset.gym_harness_code),
                "evaluator_lines": len(dataset.evaluator_code.splitlines()),
                "gym_harness_lines": len(dataset.gym_harness_code.splitlines()),
            },
        )

        # Optional CREEM credit debit
        if self._creem.enabled and req.creem_credit_account_id:
            try:
                await self._creem.debit_account(
                    account_id=req.creem_credit_account_id,
                    amount=self._settings.creem_credits_per_verify,
                    reference=f"chronogym_forge:{dataset_id}",
                    idempotency_key=f"debit_{dataset_id}",
                )
            except CreemError as exc:
                dataset.warnings.append(f"CREEM credit debit warning: {exc}")

        dataset.duration_ms = int((time.perf_counter() - t0) * 1000)
        await self._store.save_dataset(dataset)
        yield ("dataset_complete", dataset.model_dump(mode="json"))

    async def _build_plan(
        self,
        req: ForgeDatasetRequest,
        cutoff_iso: str,
        provider: str,
    ) -> dict[str, Any]:
        """Plan Keenable queries and task blueprints using LLM with deterministic fallback."""
        if provider != "heuristic":
            user_msg = (
                f"Training brief: {req.prompt}\n"
                f"Target model: {req.target_model}\n"
                f"Training algorithm: {req.training_method}\n"
                f"Cutoff timestamp: {cutoff_iso}\n"
                f"Number of tasks requested: {req.num_tasks}\n"
                f"Allowed task types: {', '.join(req.task_types)}\n"
            )
            try:
                raw = await self._llm.complete_json(
                    system_prompt=FORGE_PLAN_SYSTEM_PROMPT,
                    user_prompt=user_msg,
                    tier="fast",
                    max_tokens=1400,
                    provider_override=req.llm_provider,
                )
                queries = [str(q).strip() for q in raw.get("search_queries", []) if str(q).strip()][:5]
                bps = raw.get("task_blueprints") or []
                if queries and bps:
                    normalized_bps: list[dict[str, Any]] = []
                    valid_types = {
                        "temporal_qa",
                        "multi_hop_research",
                        "forecasting_resolution",
                        "fact_change_detection",
                        "code_doc_lookup",
                    }
                    for i in range(req.num_tasks):
                        src = bps[i % len(bps)] if isinstance(bps[i % len(bps)], dict) else {}
                        tt = src.get("task_type")
                        if tt not in valid_types:
                            tt = req.task_types[i % len(req.task_types)]
                        diff = src.get("difficulty")
                        if diff not in {"easy", "medium", "hard"}:
                            diff = ["easy", "medium", "hard"][i % 3]
                        normalized_bps.append(
                            {
                                "focus_topic": str(src.get("focus_topic") or queries[i % len(queries)]),
                                "task_type": tt,
                                "difficulty": diff,
                            }
                        )
                    return {
                        "dataset_name": str(raw.get("dataset_name") or f"{req.target_model} Temporal RL Suite")[:120],
                        "search_queries": queries,
                        "task_blueprints": normalized_bps,
                    }
            except LLMError as exc:
                logger.warning("LLM forge plan failed, using heuristic plan: %s", exc)

        queries = _clean_query_tokens(req.prompt)
        blueprints = [
            {
                "focus_topic": queries[i % len(queries)],
                "task_type": req.task_types[i % len(req.task_types)],
                "difficulty": ["easy", "medium", "hard"][i % 3],
            }
            for i in range(req.num_tasks)
        ]
        short_topic = " ".join(req.prompt.split()[:6]).rstrip(".,;:")
        return {
            "dataset_name": f"{req.target_model} · {short_topic} ({cutoff_iso[:10]})"[:120],
            "search_queries": queries,
            "task_blueprints": blueprints,
        }

    async def _synthesize_task(
        self,
        *,
        idx: int,
        blueprint: dict[str, Any],
        req: ForgeDatasetRequest,
        cutoff_iso: str,
        eval_iso: str,
        policy: EnvPolicy,
        pre_evidence: list[WebEvidenceItem],
        post_evidence: list[WebEvidenceItem],
    ) -> RLTask:
        """Synthesize a single verifiable RLTask from dual-era Keenable evidence."""
        task_id = f"task_{idx + 1:02d}"
        task_type: TaskType = blueprint["task_type"]
        difficulty = blueprint["difficulty"]
        focus_topic = blueprint["focus_topic"]

        # Partition evidence so each task focuses on distinct primary sources when available
        pre_slice = (
            [pre_evidence[(idx + k) % len(pre_evidence)] for k in range(min(3, len(pre_evidence)))]
            if pre_evidence
            else []
        )
        post_slice = (
            [post_evidence[(idx + k) % len(post_evidence)] for k in range(min(2, len(post_evidence)))]
            if post_evidence
            else []
        )

        provider = self._llm.resolve_provider(req.llm_provider)
        if provider != "heuristic" and (pre_slice or post_slice):
            pre_block = "\n".join(
                f"- [{e.published_at or 'pre-cutoff'}] {e.title} ({e.url}): {e.snippet[:420]}"
                for e in pre_slice
            ) or "(No pre-cutoff snippets found)"
            post_block = "\n".join(
                f"- [{e.published_at or 'post-cutoff'}] {e.title} ({e.url}): {e.snippet[:420]}"
                for e in post_slice
            ) or "(No post-cutoff snippets found)"

            user_msg = (
                f"User training brief: {req.prompt}\n"
                f"Target model: {req.target_model} ({req.training_method})\n"
                f"Task focus: {focus_topic}\n"
                f"Task type: {task_type} | Difficulty: {difficulty}\n"
                f"CUTOFF_TIMESTAMP: {cutoff_iso}\n\n"
                f"=== PRE-CUTOFF WEB STATE (W <= {cutoff_iso}) ===\n{pre_block}\n\n"
                f"=== POST-CUTOFF WEB STATE (W > {cutoff_iso}) ===\n{post_block}\n"
            )
            try:
                raw = await self._llm.complete_json(
                    system_prompt=FORGE_TASK_SYSTEM_PROMPT,
                    user_prompt=user_msg,
                    tier="strong",
                    max_tokens=1800,
                    provider_override=req.llm_provider,
                )
                rubric_items: list[EvalRubricItem] = []
                for r in raw.get("rubric") or []:
                    if not isinstance(r, dict):
                        continue
                    ct = r.get("check_type", "exact_fact")
                    if ct not in {"exact_fact", "numeric_match", "citation_grounding", "temporal_compliance", "llm_rubric"}:
                        ct = "exact_fact"
                    rubric_items.append(
                        EvalRubricItem(
                            criterion=str(r.get("criterion", "Factual accuracy")),
                            weight=max(0.05, min(float(r.get("weight", 0.33)), 1.0)),
                            check_type=ct,
                            expected_signals=[str(s) for s in r.get("expected_signals", []) if str(s).strip()][:5],
                        )
                    )
                if not rubric_items:
                    rubric_items = self._default_rubric(raw.get("key_facts") or [], raw.get("numeric_targets") or [])

                return RLTask(
                    task_id=task_id,
                    title=str(raw.get("title") or f"{focus_topic} ({task_type})")[:140],
                    task_type=task_type,
                    difficulty=difficulty,
                    prompt=str(raw.get("prompt") or f"As of {cutoff_iso[:10]}, investigate {focus_topic} and cite verifiable sources."),
                    cutoff_timestamp=cutoff_iso,
                    eval_timestamp=eval_iso,
                    reference_answer=str(raw.get("reference_answer") or ""),
                    key_facts=[str(x) for x in raw.get("key_facts", []) if str(x).strip()][:6],
                    numeric_targets=[str(x) for x in raw.get("numeric_targets", []) if str(x).strip()][:6],
                    required_citations=[str(x) for x in raw.get("required_citations", []) if str(x).strip()][:4]
                    or [e.url for e in pre_slice[:2]],
                    leakage_markers=[str(x) for x in raw.get("leakage_markers", []) if str(x).strip()][:5],
                    rubric=rubric_items,
                    env_policy=policy,
                    pre_cutoff_evidence=pre_slice,
                    post_cutoff_evidence=post_slice,
                )
            except LLMError as exc:
                logger.warning("LLM task synthesis failed for %s, falling back to heuristic: %s", task_id, exc)

        return self._heuristic_task(
            task_id=task_id,
            task_type=task_type,
            difficulty=difficulty,
            focus_topic=focus_topic,
            cutoff_iso=cutoff_iso,
            eval_iso=eval_iso,
            policy=policy,
            pre_slice=pre_slice,
            post_slice=post_slice,
        )

    def _heuristic_task(
        self,
        *,
        task_id: str,
        task_type: TaskType,
        difficulty: str,
        focus_topic: str,
        cutoff_iso: str,
        eval_iso: str,
        policy: EnvPolicy,
        pre_slice: list[WebEvidenceItem],
        post_slice: list[WebEvidenceItem],
    ) -> RLTask:
        """Deterministic Keenable-grounded task synthesizer when running keyless/heuristic."""
        primary = pre_slice[0] if pre_slice else None
        post_primary = post_slice[0] if post_slice else None

        title = primary.title[:110] if primary and primary.title else f"Temporal Research: {focus_topic}"
        pre_text = " ".join(e.snippet for e in pre_slice)
        post_text = " ".join(e.snippet for e in post_slice)

        pre_anchors = extract_factual_anchors(pre_text)
        post_anchors = [
            a for a in extract_factual_anchors(post_text)
            if a.lower() not in {p.lower() for p in pre_anchors}
        ]

        if task_type == "forecasting_resolution":
            prompt = (
                f"Operating strictly as of {cutoff_iso[:10]} (no post-cutoff information allowed), "
                f"analyze the available public evidence on '{title}' and state the current verified status, "
                f"key figures, and primary sources."
            )
        elif task_type == "fact_change_detection":
            prompt = (
                f"Using only web records available on or before {cutoff_iso[:10]}, determine the exact documented "
                f"terms, figures, or specifications for '{title}'. Cite your pre-cutoff URLs."
            )
        else:
            prompt = (
                f"As of {cutoff_iso[:10]}, what do verifiable public sources report regarding '{title}'? "
                f"Provide concrete facts, exact numbers/dates where available, and cite source URLs."
            )

        if primary and primary.snippet:
            ref_answer = f"As of {cutoff_iso[:10]}, {primary.title} reports: {primary.snippet[:360]} (Source: {primary.url})"
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", primary.snippet) if len(s.strip()) > 20]
            key_facts = sentences[:3] or [primary.snippet[:160]]
        else:
            ref_answer = f"Verify documented state of {focus_topic} as of {cutoff_iso[:10]} using pre-cutoff records."
            key_facts = [f"Grounded pre-cutoff verification for {focus_topic}"]

        leakage_markers: list[str] = []
        if post_anchors:
            leakage_markers.extend(post_anchors[:4])
        elif post_primary and post_primary.title:
            pre_low = pre_text.lower()
            if post_primary.title.lower() not in pre_low:
                leakage_markers.append(post_primary.title[:100])

        citations = [e.url for e in pre_slice[:2]]
        return RLTask(
            task_id=task_id,
            title=title,
            task_type=task_type,
            difficulty=difficulty if difficulty in {"easy", "medium", "hard"} else "medium",
            prompt=prompt,
            cutoff_timestamp=cutoff_iso,
            eval_timestamp=eval_iso,
            reference_answer=ref_answer,
            key_facts=key_facts,
            numeric_targets=pre_anchors[:4],
            required_citations=citations,
            leakage_markers=leakage_markers[:4],
            rubric=self._default_rubric(key_facts, pre_anchors[:4]),
            env_policy=policy,
            pre_cutoff_evidence=pre_slice,
            post_cutoff_evidence=post_slice,
        )

    @staticmethod
    def _default_rubric(key_facts: list[str], numeric_targets: list[str]) -> list[EvalRubricItem]:
        return [
            EvalRubricItem(
                criterion="Factual accuracy grounded in pre-cutoff web state",
                weight=0.50,
                check_type="exact_fact",
                expected_signals=key_facts[:3],
            ),
            EvalRubricItem(
                criterion="Exact numerical, pricing, or date precision",
                weight=0.25,
                check_type="numeric_match",
                expected_signals=numeric_targets[:3],
            ),
            EvalRubricItem(
                criterion="Zero post-cutoff leakage and valid source citations",
                weight=0.25,
                check_type="temporal_compliance",
                expected_signals=["No post-cutoff facts", "Grounded pre-cutoff URLs"],
            ),
        ]
