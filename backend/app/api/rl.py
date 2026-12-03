"""ChronoGym RL Platform API routes: Task Forge, Time-Locked Gym Proxy, and Anti-Cheat Auditor."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse

from app.api.deps import (
    get_rl_auditor,
    get_rl_env,
    get_rl_forge,
    get_rl_sanitizer,
    get_rl_store,
)
from app.rl.anticheat import AntiCheatAuditor
from app.rl.environment import TimeLockedEnvManager
from app.rl.forge import (
    RLTaskForge,
    export_dataset_jsonl,
    generate_evaluator_python,
    generate_gym_harness_python,
)
from app.rl.sanitizer import PreRLSanitizer
from app.rl.schemas import (
    AntiCheatAuditReport,
    AntiCheatAuditRequest,
    AntiCheatAuditSummary,
    EnvSession,
    EnvSessionCreateRequest,
    EnvSubmitRequest,
    EnvSubmitResponse,
    EnvToolCallRequest,
    EnvToolCallResult,
    ForgeDatasetRequest,
    RLDataset,
    RLDatasetSummary,
    RolloutRequest,
    RolloutResponse,
    SanitizationReport,
    SanitizationSummary,
    SanitizeDatasetRequest,
)
from app.rl.storage import RLStore

router = APIRouter(prefix="/api/v1/rl", tags=["chronogym-rl"])


# ---------------------------------------------------------------------------
# Pillar 1: Prompt-to-RL-Task Forge & Dataset Exports
# ---------------------------------------------------------------------------


@router.post("/forge", response_model=RLDataset)
async def forge_dataset(
    body: ForgeDatasetRequest,
    forge: RLTaskForge = Depends(get_rl_forge),
) -> RLDataset:
    """Prompt ChronoGym to synthesize a Keenable-grounded RL dataset, rubric, evaluator, and Gym harness."""
    try:
        return await forge.forge_dataset(body)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/forge/stream")
async def forge_dataset_stream(
    body: ForgeDatasetRequest,
    forge: RLTaskForge = Depends(get_rl_forge),
) -> StreamingResponse:
    """Live Server-Sent Events (SSE) stream emitting planning, dual-era corpus, and each RL task as generated."""

    async def _sse() -> AsyncIterator[str]:
        async for event_name, payload in forge.forge_dataset_stream(body):
            encoded = json.dumps(payload, default=str)
            yield f"event: {event_name}\ndata: {encoded}\n\n"

    return StreamingResponse(
        _sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/datasets", response_model=list[RLDatasetSummary])
async def list_datasets(
    limit: int = 20,
    store: RLStore = Depends(get_rl_store),
) -> list[RLDatasetSummary]:
    return await store.list_datasets(limit=limit)


@router.get("/datasets/{dataset_id}", response_model=RLDataset)
async def get_dataset(
    dataset_id: str,
    store: RLStore = Depends(get_rl_store),
) -> RLDataset:
    ds = await store.get_dataset(dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
    return ds


@router.get("/datasets/{dataset_id}/jsonl", response_class=PlainTextResponse)
async def download_dataset_jsonl(
    dataset_id: str,
    store: RLStore = Depends(get_rl_store),
) -> PlainTextResponse:
    ds = await store.get_dataset(dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
    return PlainTextResponse(
        content=export_dataset_jsonl(ds),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{dataset_id}.jsonl"'},
    )


@router.get("/datasets/{dataset_id}/evaluator.py", response_class=PlainTextResponse)
async def download_evaluator_code(
    dataset_id: str,
    store: RLStore = Depends(get_rl_store),
) -> PlainTextResponse:
    ds = await store.get_dataset(dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
    code = ds.evaluator_code or generate_evaluator_python(ds)
    return PlainTextResponse(
        content=code,
        media_type="text/x-python",
        headers={"Content-Disposition": f'attachment; filename="{dataset_id}_evaluator.py"'},
    )


@router.get("/datasets/{dataset_id}/gym_harness.py", response_class=PlainTextResponse)
async def download_gym_harness_code(
    dataset_id: str,
    store: RLStore = Depends(get_rl_store),
) -> PlainTextResponse:
    ds = await store.get_dataset(dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
    code = ds.gym_harness_code or generate_gym_harness_python(ds)
    return PlainTextResponse(
        content=code,
        media_type="text/x-python",
        headers={"Content-Disposition": f'attachment; filename="{dataset_id}_gym_harness.py"'},
    )


@router.delete("/datasets/{dataset_id}")
async def delete_dataset(
    dataset_id: str,
    store: RLStore = Depends(get_rl_store),
) -> dict[str, bool]:
    deleted = await store.delete_dataset(dataset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
    return {"deleted": True}


# ---------------------------------------------------------------------------
# Pillar 2: Time-Locked RL Environment & Policy Proxy
# ---------------------------------------------------------------------------


@router.post("/env/sessions", response_model=EnvSession)
async def create_env_session(
    body: EnvSessionCreateRequest,
    env: TimeLockedEnvManager = Depends(get_rl_env),
) -> EnvSession:
    """Create a time-locked RL episode session locked to cutoff_timestamp and tool/domain policy."""
    try:
        return await env.create_session(body)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/env/sessions", response_model=list[EnvSession])
async def list_env_sessions(
    limit: int = 20,
    store: RLStore = Depends(get_rl_store),
) -> list[EnvSession]:
    return await store.list_sessions(limit=limit)


@router.get("/env/sessions/{session_id}", response_model=EnvSession)
async def get_env_session(
    session_id: str,
    env: TimeLockedEnvManager = Depends(get_rl_env),
) -> EnvSession:
    try:
        return await env.get_session(session_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/env/sessions/{session_id}/tool", response_model=EnvToolCallResult)
async def env_tool_step(
    session_id: str,
    body: EnvToolCallRequest,
    env: TimeLockedEnvManager = Depends(get_rl_env),
) -> EnvToolCallResult:
    """Execute a single time-locked Keenable search or fetch call inside the episode sandbox."""
    try:
        return await env.execute_tool(session_id, body)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/env/sessions/{session_id}/rollout", response_model=RolloutResponse)
async def env_autonomous_rollout(
    session_id: str,
    body: RolloutRequest,
    env: TimeLockedEnvManager = Depends(get_rl_env),
) -> RolloutResponse:
    """Run an autonomous demo agent inside the time-locked environment and optionally audit the trajectory."""
    try:
        return await env.run_rollout(session_id, body)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/env/sessions/{session_id}/submit", response_model=EnvSubmitResponse)
async def env_submit_answer(
    session_id: str,
    body: EnvSubmitRequest,
    env: TimeLockedEnvManager = Depends(get_rl_env),
) -> EnvSubmitResponse:
    """Submit the trainee agent's final answer, close the episode, and compute anti-cheat shaped RL reward."""
    try:
        return await env.submit_answer(session_id, body)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Pillar 3: Anti-Cheat & Temporal Contamination Trajectory Auditor
# ---------------------------------------------------------------------------


@router.post("/audit", response_model=AntiCheatAuditReport)
async def audit_trajectory(
    body: AntiCheatAuditRequest,
    auditor: AntiCheatAuditor = Depends(get_rl_auditor),
) -> AntiCheatAuditReport:
    """Audit (question, answer, trajectory_logs, cutoff_timestamp) against dual-era Keenable internet states."""
    try:
        return await auditor.audit_trajectory(body)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/audit/stream")
async def audit_trajectory_stream(
    body: AntiCheatAuditRequest,
    auditor: AntiCheatAuditor = Depends(get_rl_auditor),
) -> StreamingResponse:
    """Live Server-Sent Events (SSE) stream for forensic anti-cheat trajectory verification."""

    async def _sse() -> AsyncIterator[str]:
        async for event_name, payload in auditor.audit_trajectory_stream(body):
            encoded = json.dumps(payload, default=str)
            yield f"event: {event_name}\ndata: {encoded}\n\n"

    return StreamingResponse(
        _sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/audits", response_model=list[AntiCheatAuditSummary])
async def list_audits(
    limit: int = 20,
    store: RLStore = Depends(get_rl_store),
) -> list[AntiCheatAuditSummary]:
    return await store.list_audits(limit=limit)


@router.get("/audits/{audit_id}", response_model=AntiCheatAuditReport)
async def get_audit(
    audit_id: str,
    store: RLStore = Depends(get_rl_store),
) -> AntiCheatAuditReport:
    report = await store.get_audit(audit_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Audit report not found: {audit_id}")
    return report


# ---------------------------------------------------------------------------
# Pillar 4: Pre-RL Injection, Poisoning & Contamination Gate
# ---------------------------------------------------------------------------


@router.post("/sanitize", response_model=SanitizationReport)
async def sanitize_dataset(
    body: SanitizeDatasetRequest,
    sanitizer: PreRLSanitizer = Depends(get_rl_sanitizer),
) -> SanitizationReport:
    """Screen a forged dataset or raw JSONL batch for prompt injections, judge hijacks, web poisoning, and contamination before RL."""
    try:
        return await sanitizer.sanitize_dataset(body)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sanitize/stream")
async def sanitize_dataset_stream(
    body: SanitizeDatasetRequest,
    sanitizer: PreRLSanitizer = Depends(get_rl_sanitizer),
) -> StreamingResponse:
    """Live Server-Sent Events (SSE) stream emitting row-by-row injection screening results and final readiness gate."""

    async def _sse() -> AsyncIterator[str]:
        async for event_name, payload in sanitizer.sanitize_dataset_stream(body):
            encoded = json.dumps(payload, default=str)
            yield f"event: {event_name}\ndata: {encoded}\n\n"

    return StreamingResponse(
        _sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/sanitizations", response_model=list[SanitizationSummary])
async def list_sanitizations(
    limit: int = 20,
    store: RLStore = Depends(get_rl_store),
) -> list[SanitizationSummary]:
    return await store.list_sanitizations(limit=limit)


@router.get("/sanitizations/{sanitization_id}", response_model=SanitizationReport)
async def get_sanitization(
    sanitization_id: str,
    store: RLStore = Depends(get_rl_store),
) -> SanitizationReport:
    report = await store.get_sanitization(sanitization_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Sanitization report not found: {sanitization_id}")
    return report


@router.get("/sanitizations/{sanitization_id}/clean.jsonl", response_class=PlainTextResponse)
async def download_clean_jsonl(
    sanitization_id: str,
    store: RLStore = Depends(get_rl_store),
) -> PlainTextResponse:
    report = await store.get_sanitization(sanitization_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Sanitization report not found: {sanitization_id}")
    return PlainTextResponse(
        content=report.clean_jsonl,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{sanitization_id}_clean.jsonl"'},
    )
