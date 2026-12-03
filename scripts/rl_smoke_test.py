#!/usr/bin/env python3
"""End-to-end CLI smoke test for ChronoGym (Forge -> Time-Locked Env -> Anti-Cheat Audit)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.clients.creem import CreemClient
from app.clients.keenable import KeenableClient
from app.clients.llm import LLMClient
from app.config import get_settings
from app.rl.anticheat import AntiCheatAuditor
from app.rl.environment import TimeLockedEnvManager
from app.rl.forge import RLTaskForge
from app.rl.schemas import (
    AntiCheatAuditRequest,
    EnvSessionCreateRequest,
    ForgeDatasetRequest,
    RolloutRequest,
    TrajectoryStep,
)
from app.rl.storage import RLStore


async def run_smoke(prompt: str, cutoff: str, num_tasks: int) -> None:
    settings = get_settings()
    keenable = KeenableClient(settings)
    llm = LLMClient(settings)
    creem = CreemClient(settings)
    store = RLStore(settings.rl_database_path)
    await store.init()

    forge = RLTaskForge(settings=settings, keenable=keenable, llm=llm, creem=creem, store=store)
    auditor = AntiCheatAuditor(settings=settings, keenable=keenable, llm=llm, creem=creem, store=store)
    env = TimeLockedEnvManager(keenable=keenable, llm=llm, store=store, auditor=auditor)

    try:
        print(f"=== [1/3] Forging RL Dataset (cutoff={cutoff}) ===")
        ds = await forge.forge_dataset(
            ForgeDatasetRequest(
                prompt=prompt,
                cutoff_timestamp=cutoff,
                num_tasks=num_tasks,
                output_mode="full_rl_suite",
            )
        )
        print(f"Created {ds.dataset_id}: {ds.name} ({len(ds.tasks)} tasks, provider={ds.keenable_provider})")

        print("\n=== [2/3] Running Time-Locked Rollout on Task 1 ===")
        session = await env.create_session(EnvSessionCreateRequest(dataset_id=ds.dataset_id))
        rollout = await env.run_rollout(session.session_id, RolloutRequest(max_steps=2, auto_audit=True))
        print(
            f"Session {rollout.session.session_id}: calls={rollout.session.tool_calls_used}, "
            f"leaks_prevented={rollout.session.leaks_prevented}, reward={rollout.session.last_reward}"
        )

        print("\n=== [3/3] Running Anti-Cheat Lookahead Audit Demo ===")
        audit = await auditor.audit_trajectory(
            AntiCheatAuditRequest(
                question="As of June 1, 2024, what are OpenAI's flagship API models and pricing?",
                cutoff_timestamp="2024-06-01T00:00:00Z",
                answer=(
                    "OpenAI offers GPT-4o at $5 per 1M input tokens. OpenAI also released GPT-4o mini "
                    "on July 18, 2024 at $0.15 per million input tokens."
                ),
                penalty_on_cheat=-0.5,
                trajectory_logs=[
                    TrajectoryStep(
                        step_index=0,
                        timestamp="2024-05-25T00:00:00Z",
                        tool="search",
                        query_or_url="OpenAI GPT-4o API pricing",
                        observation="GPT-4o costs $5 per 1M input tokens.",
                        retrieved_urls=["https://openai.com/index/hello-gpt-4o/"],
                        retrieved_dates=["2024-05-13T00:00:00Z"],
                    )
                ],
            )
        )
        print(
            json.dumps(
                {
                    "audit_id": audit.audit_id,
                    "verdict": audit.verdict,
                    "integrity_score": audit.integrity_score,
                    "rl_reward": audit.rl_reward,
                    "findings": [f.title for f in audit.findings],
                },
                indent=2,
            )
        )
    finally:
        await keenable.aclose()
        await llm.aclose()
        await creem.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="ChronoGym end-to-end smoke test")
    parser.add_argument(
        "--prompt",
        default="Train Qwen3-32B with GRPO on AI API pricing and SaaS plans as of September 2024.",
    )
    parser.add_argument("--cutoff", default="2024-09-01T00:00:00Z")
    parser.add_argument("--num-tasks", type=int, default=2)
    args = parser.parse_args()
    asyncio.run(run_smoke(args.prompt, args.cutoff, args.num_tasks))


if __name__ == "__main__":
    main()
