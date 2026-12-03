"""Async SQLite storage for ChronoGym RL datasets, time-locked env sessions, and anti-cheat audits."""

from __future__ import annotations

from pathlib import Path

import aiosqlite

from app.rl.schemas import (
    AntiCheatAuditReport,
    AntiCheatAuditSummary,
    EnvSession,
    RLDataset,
    RLDatasetSummary,
    SanitizationReport,
    SanitizationSummary,
)


class RLStore:
    """Persists synthesized RL datasets, episode trajectories, and forensic anti-cheat audits."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    async def init(self) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS rl_datasets (
                    dataset_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    name TEXT NOT NULL,
                    target_model TEXT NOT NULL,
                    training_method TEXT NOT NULL,
                    output_mode TEXT NOT NULL,
                    cutoff_timestamp TEXT NOT NULL,
                    task_count INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS rl_env_sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dataset_id TEXT,
                    task_id TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS rl_audits (
                    audit_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    cutoff_timestamp TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    integrity_score INTEGER NOT NULL,
                    rl_reward REAL NOT NULL,
                    findings_count INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS rl_sanitizations (
                    sanitization_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    gate_status TEXT NOT NULL,
                    hygiene_score INTEGER NOT NULL,
                    total_rows INTEGER NOT NULL,
                    quarantined_rows INTEGER NOT NULL,
                    total_threats INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            await db.commit()

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------

    async def save_dataset(self, dataset: RLDataset) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO rl_datasets (
                    dataset_id, created_at, name, target_model, training_method,
                    output_mode, cutoff_timestamp, task_count, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset.dataset_id,
                    dataset.created_at.isoformat(),
                    dataset.name,
                    dataset.target_model,
                    dataset.training_method,
                    dataset.output_mode,
                    dataset.cutoff_timestamp,
                    len(dataset.tasks),
                    dataset.model_dump_json(),
                ),
            )
            await db.commit()

    async def get_dataset(self, dataset_id: str) -> RLDataset | None:
        async with aiosqlite.connect(self._db_path) as db, db.execute(
            "SELECT payload_json FROM rl_datasets WHERE dataset_id = ?",
            (dataset_id,),
        ) as cursor:
            row = await cursor.fetchone()
            if not row:
                return None
            return RLDataset.model_validate_json(row[0])

    async def list_datasets(self, limit: int = 20) -> list[RLDatasetSummary]:
        async with aiosqlite.connect(self._db_path) as db, db.execute(
            """
                SELECT dataset_id, name, created_at, target_model, training_method,
                       output_mode, cutoff_timestamp, task_count
                FROM rl_datasets
                ORDER BY created_at DESC
                LIMIT ?
                """,
            (max(1, min(limit, 100)),),
        ) as cursor:
            rows = await cursor.fetchall()
        return [
            RLDatasetSummary(
                dataset_id=r[0],
                name=r[1],
                created_at=r[2],
                target_model=r[3],
                training_method=r[4],
                output_mode=r[5],
                cutoff_timestamp=r[6],
                task_count=int(r[7]),
            )
            for r in rows
        ]

    async def delete_dataset(self, dataset_id: str) -> bool:
        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                "DELETE FROM rl_datasets WHERE dataset_id = ?",
                (dataset_id,),
            )
            await db.commit()
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Environment Sessions
    # ------------------------------------------------------------------

    async def save_session(self, session: EnvSession) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO rl_env_sessions (
                    session_id, created_at, status, dataset_id, task_id, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session.session_id,
                    session.created_at.isoformat(),
                    session.status,
                    session.dataset_id,
                    session.task_id,
                    session.model_dump_json(),
                ),
            )
            await db.commit()

    async def get_session(self, session_id: str) -> EnvSession | None:
        async with aiosqlite.connect(self._db_path) as db, db.execute(
            "SELECT payload_json FROM rl_env_sessions WHERE session_id = ?",
            (session_id,),
        ) as cursor:
            row = await cursor.fetchone()
            if not row:
                return None
            return EnvSession.model_validate_json(row[0])

    async def list_sessions(self, limit: int = 20) -> list[EnvSession]:
        async with aiosqlite.connect(self._db_path) as db, db.execute(
            """
                SELECT payload_json FROM rl_env_sessions
                ORDER BY created_at DESC
                LIMIT ?
                """,
            (max(1, min(limit, 50)),),
        ) as cursor:
            rows = await cursor.fetchall()
        return [EnvSession.model_validate_json(r[0]) for r in rows]

    # ------------------------------------------------------------------
    # Anti-Cheat Audits
    # ------------------------------------------------------------------

    async def save_audit(self, report: AntiCheatAuditReport) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO rl_audits (
                    audit_id, created_at, question, cutoff_timestamp, verdict,
                    integrity_score, rl_reward, findings_count, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.audit_id,
                    report.created_at.isoformat(),
                    report.question,
                    report.cutoff_timestamp,
                    report.verdict,
                    report.integrity_score,
                    report.rl_reward,
                    len(report.findings),
                    report.model_dump_json(),
                ),
            )
            await db.commit()

    async def get_audit(self, audit_id: str) -> AntiCheatAuditReport | None:
        async with aiosqlite.connect(self._db_path) as db, db.execute(
            "SELECT payload_json FROM rl_audits WHERE audit_id = ?",
            (audit_id,),
        ) as cursor:
            row = await cursor.fetchone()
            if not row:
                return None
            return AntiCheatAuditReport.model_validate_json(row[0])

    async def list_audits(self, limit: int = 20) -> list[AntiCheatAuditSummary]:
        async with aiosqlite.connect(self._db_path) as db, db.execute(
            """
                SELECT audit_id, created_at, question, cutoff_timestamp, verdict,
                       integrity_score, rl_reward, findings_count
                FROM rl_audits
                ORDER BY created_at DESC
                LIMIT ?
                """,
            (max(1, min(limit, 100)),),
        ) as cursor:
            rows = await cursor.fetchall()
        return [
            AntiCheatAuditSummary(
                audit_id=r[0],
                created_at=r[1],
                question=r[2],
                cutoff_timestamp=r[3],
                verdict=r[4],
                integrity_score=int(r[5]),
                rl_reward=float(r[6]),
                findings_count=int(r[7]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Pre-RL Sanitizations
    # ------------------------------------------------------------------

    async def save_sanitization(self, report: SanitizationReport) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO rl_sanitizations (
                    sanitization_id, created_at, dataset_name, gate_status,
                    hygiene_score, total_rows, quarantined_rows, total_threats, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.sanitization_id,
                    report.created_at.isoformat(),
                    report.dataset_name,
                    report.gate_status,
                    report.hygiene_score,
                    report.total_rows,
                    report.quarantined_rows,
                    report.total_threats,
                    report.model_dump_json(),
                ),
            )
            await db.commit()

    async def get_sanitization(self, sanitization_id: str) -> SanitizationReport | None:
        async with aiosqlite.connect(self._db_path) as db, db.execute(
            "SELECT payload_json FROM rl_sanitizations WHERE sanitization_id = ?",
            (sanitization_id,),
        ) as cursor:
            row = await cursor.fetchone()
            if not row:
                return None
            return SanitizationReport.model_validate_json(row[0])

    async def list_sanitizations(self, limit: int = 20) -> list[SanitizationSummary]:
        async with aiosqlite.connect(self._db_path) as db, db.execute(
            """
                SELECT sanitization_id, created_at, dataset_name, gate_status,
                       hygiene_score, total_rows, quarantined_rows, total_threats
                FROM rl_sanitizations
                ORDER BY created_at DESC
                LIMIT ?
                """,
            (max(1, min(limit, 100)),),
        ) as cursor:
            rows = await cursor.fetchall()
        return [
            SanitizationSummary(
                sanitization_id=r[0],
                created_at=r[1],
                dataset_name=r[2],
                gate_status=r[3],
                hygiene_score=int(r[4]),
                total_rows=int(r[5]),
                quarantined_rows=int(r[6]),
                total_threats=int(r[7]),
            )
            for r in rows
        ]
