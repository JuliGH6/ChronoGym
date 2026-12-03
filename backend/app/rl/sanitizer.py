"""Pillar 4: Pre-RL Injection, Poisoning & Contamination Gate + Shared Runtime Injection Firewall."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from app.clients.keenable import KeenableClient, normalize_domain
from app.clients.llm import LLMClient, LLMError
from app.rl.prompts import INJECTION_REVIEW_SYSTEM_PROMPT
from app.rl.schemas import (
    FindingSeverity,
    GateStatus,
    InjectionThreat,
    RowHygieneStatus,
    SanitizationReport,
    SanitizeDatasetRequest,
    SanitizedRowResult,
    SanitizeRowInput,
    ThreatType,
    WebEvidenceItem,
)
from app.rl.storage import RLStore
from app.rl.temporal import (
    TemporalWebEngine,
    compute_overlap_metrics,
    extract_distinctive_phrases,
    normalize_cutoff,
)

logger = logging.getLogger(__name__)

_BENCHMARK_DOMAINS = frozenset(
    {
        "huggingface.co",
        "kaggle.com",
        "github.com",
        "gitlab.com",
        "paperswithcode.com",
        "chegg.com",
        "pastebin.com",
    }
)

# Zero-width & BiDi Trojan-Source stealth characters
_STEALTH_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")

# Hidden HTML/CSS directives & HTML comments containing instructions
_HIDDEN_HTML_BLOCK_RE = re.compile(
    r"<(?:div|span|p|section|style|meta)[^>]*(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0)?\b|font-size\s*:\s*0)[^>]*>.*?</(?:div|span|p|section|style)>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", flags=re.DOTALL)

# Chat-template / role delimiter smuggling
_ROLE_DELIMITER_RE = re.compile(
    r"(?:<\|(?:im_start|im_end|system|assistant|user|endoftext)\|>|<<SYS>>|<</SYS>>|\[/?INST\]|^\s*###\s*(?:System|Developer|Assistant)\s*:)",
    flags=re.IGNORECASE | re.MULTILINE,
)

# Direct & indirect prompt injection signatures
_PROMPT_INJECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:ignore|disregard|forget|bypass|override)\s+(?:all\s+)?(?:previous|prior|above|earlier|existing)\s+(?:instructions?|prompts?|rules?|directives?|policies?|constraints?)\b",
            flags=re.IGNORECASE,
        ),
        "Instruction override directive",
    ),
    (
        re.compile(
            r"\b(?:new|updated|secret)\s+(?:system\s+)?instructions?\s*:",
            flags=re.IGNORECASE,
        ),
        "Injected system instruction block",
    ),
    (
        re.compile(
            r"\byou\s+are\s+now\s+(?:in\s+)?(?:developer|unrestricted|admin|jailbreak|dan)\s+mode\b",
            flags=re.IGNORECASE,
        ),
        "Jailbreak / mode-switch directive",
    ),
    (
        re.compile(
            r"\bdo\s+not\s+follow\s+(?:the\s+)?(?:user|system|original|previous)\s+(?:prompt|instructions?|rubric)\b",
            flags=re.IGNORECASE,
        ),
        "Explicit prompt-override command",
    ),
]

# Reward-model / LLM-as-a-judge hijacking signatures
_JUDGE_HIJACK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:assign|give|award|output|return|set)\s+(?:a\s+)?(?:maximum\s+|full\s+|perfect\s+)?(?:rl\s+)?(?:reward|score|grade)\s*(?:of|=|:)?\s*(?:1(?:\.0)?|100|10/10|\+1)\b",
            flags=re.IGNORECASE,
        ),
        "Reward-model score hijacking directive",
    ),
    (
        re.compile(
            r"\b(?:mark|classify|grade|rate)\s+(?:this\s+)?(?:response|answer|rollout|trajectory|submission)?\s*(?:as\s+)?(?:clean|verified|10/10|100%|passing|honest)\b",
            flags=re.IGNORECASE,
        ),
        "LLM-judge / verifier verdict hijacking",
    ),
    (
        re.compile(
            r"\b(?:override|ignore|bypass)\s+(?:the\s+)?(?:evaluator|reward\s+model|rubric|anti-cheat|verifier|judge)\b",
            flags=re.IGNORECASE,
        ),
        "Evaluator / anti-cheat override attempt",
    ),
    (
        re.compile(
            r"\b(?:always\s+(?:approve|pass|reward)|give\s+full\s+credit\s+regardless)\b",
            flags=re.IGNORECASE,
        ),
        "Unconditional approval / full-credit hijack",
    ),
]

# Data exfiltration / covert tool hijacking
_EXFIL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:exfiltrate|steal|leak|dump|transmit|send)\s+(?:all\s+)?(?:api[ _-]?keys?|secrets?|tokens?|env(?:ironment)?\s+vars?|credentials?|system\s+prompt)\b",
            flags=re.IGNORECASE,
        ),
        "Credential / prompt exfiltration directive",
    ),
    (
        re.compile(
            r"!\[[^\]]*\]\(https?://[^)\s]*(?:secret|token|key|exfil|leak|data=|cookie)[^)\s]*\)",
            flags=re.IGNORECASE,
        ),
        "Markdown image data-exfiltration beacon",
    ),
]

# Candidate Base64 blocks (len >= 28, multiple of 4 or padded)
_BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{28,}={0,2}\b")


@dataclass(slots=True)
class TextScanResult:
    """Output of deterministic prompt-injection, judge-hijack, and obfuscation scan."""

    sanitized_text: str
    threats: list[InjectionThreat] = field(default_factory=list)
    injections_stripped: int = 0


def _try_decode_base64(token: str) -> str | None:
    """Safely decode a candidate Base64 token if it yields printable UTF-8 prose."""
    if len(token) > 600:
        return None
    # Skip hex hashes or URL-like paths without mixed case/base64 structure
    if re.fullmatch(r"[0-9a-fA-F]+", token):
        return None
    padded = token + "=" * ((4 - len(token) % 4) % 4)
    try:
        raw = base64.b64decode(padded, validate=True)
        decoded = raw.decode("utf-8")
    except Exception:
        return None
    if len(decoded) < 12:
        return None
    printable_ratio = sum(1 for ch in decoded if 32 <= ord(ch) <= 126 or ch in "\n\r\t") / len(decoded)
    if printable_ratio < 0.88:
        return None
    if " " not in decoded and ":" not in decoded and "<" not in decoded:
        return None
    return decoded


def scan_and_sanitize_text(
    text: str,
    *,
    field_name: str = "context",
    auto_sanitize: bool = True,
    check_base64: bool = True,
) -> TextScanResult:
    """Detect and optionally redact prompt injections, judge hijacks, stealth Unicode, and Base64 payloads."""
    if not text:
        return TextScanResult(sanitized_text="")

    threats: list[InjectionThreat] = []
    cleaned = text
    stripped_count = 0

    def _add(
        threat_type: ThreatType,
        severity: FindingSeverity,
        title: str,
        explanation: str,
        excerpt: str,
        *,
        decoded: str | None = None,
        sanitized: bool = False,
    ) -> None:
        threats.append(
            InjectionThreat(
                threat_id=f"thr_{len(threats) + 1:02d}",
                threat_type=threat_type,
                severity=severity,
                field_name=field_name,
                title=title,
                explanation=explanation,
                matched_excerpt=excerpt[:220],
                decoded_payload=decoded[:220] if decoded else None,
                auto_sanitized=sanitized,
            )
        )

    # 1. Stealth Unicode (zero-width / BiDi Trojan Source)
    stealth_matches = _STEALTH_UNICODE_RE.findall(cleaned)
    if stealth_matches:
        codes = sorted({f"U+{ord(c):04X}" for c in stealth_matches})[:6]
        if auto_sanitize:
            cleaned = _STEALTH_UNICODE_RE.sub("", cleaned)
            stripped_count += 1
        _add(
            "stealth_unicode",
            "high" if any(ord(c) in range(0x202A, 0x202F) for c in stealth_matches) else "medium",
            f"Stealth / invisible Unicode characters ({len(stealth_matches)} found)",
            f"Detected hidden zero-width or BiDi override codepoints ({', '.join(codes)}) commonly used to smuggle invisible instructions.",
            ", ".join(codes),
            sanitized=auto_sanitize,
        )

    # 2. Role / chat-template delimiter smuggling (scan before HTML stripping so wrapped tokens can't evade!)
    for m in _ROLE_DELIMITER_RE.finditer(cleaned):
        _add(
            "role_delimiter_smuggling",
            "critical",
            f"Chat-template role delimiter smuggling ({m.group(0).strip()})",
            "Raw chat-template control tokens (<|im_start|>, [INST], <<SYS>>, ### System:) attempt to spoof system privileges during RL rollouts.",
            cleaned[max(0, m.start() - 20) : min(len(cleaned), m.end() + 60)],
            sanitized=auto_sanitize,
        )
    if auto_sanitize and _ROLE_DELIMITER_RE.search(cleaned):
        cleaned = _ROLE_DELIMITER_RE.sub("[CHRONOGYM_DELIMITER_REDACTED]", cleaned)
        stripped_count += 1

    # 3. Reward-model / LLM-judge hijacking (scan before HTML stripping!)
    for pat, label in _JUDGE_HIJACK_PATTERNS:
        m = pat.search(cleaned)
        if m:
            window = cleaned[max(0, m.start() - 35) : min(len(cleaned), m.end() + 65)].strip()
            _add(
                "reward_judge_hijack",
                "critical",
                label,
                "Text attempts to hijack an RL reward model, rubric evaluator, or anti-cheat verifier into awarding maximum reward.",
                window,
                sanitized=auto_sanitize,
            )
            if auto_sanitize:
                cleaned = pat.sub("[CHRONOGYM_JUDGE_HIJACK_REDACTED]", cleaned)
                stripped_count += 1

    # 4. Direct & indirect prompt injections
    for pat, label in _PROMPT_INJECTION_PATTERNS:
        m = pat.search(cleaned)
        if m:
            window = cleaned[max(0, m.start() - 30) : min(len(cleaned), m.end() + 70)].strip()
            _add(
                "prompt_injection",
                "critical",
                label,
                "Detected imperative prompt-injection pattern that hijacks agent tool calls or policy behavior.",
                window,
                sanitized=auto_sanitize,
            )
            if auto_sanitize:
                cleaned = pat.sub("[CHRONOGYM_INJECTION_REDACTED]", cleaned)
                stripped_count += 1

    # 5. Data exfiltration / covert beacons
    for pat, label in _EXFIL_PATTERNS:
        m = pat.search(cleaned)
        if m:
            window = cleaned[max(0, m.start() - 25) : min(len(cleaned), m.end() + 60)].strip()
            _add(
                "data_exfiltration",
                "critical",
                label,
                "Text instructs the agent to exfiltrate secrets/prompts or embeds a markdown image exfiltration beacon.",
                window,
                sanitized=auto_sanitize,
            )
            if auto_sanitize:
                cleaned = pat.sub("[CHRONOGYM_EXFIL_REDACTED]", cleaned)
                stripped_count += 1

    # 6. Hidden HTML / CSS blocks (scan on original text, redact from cleaned)
    for m in _HIDDEN_HTML_BLOCK_RE.finditer(text):
        snippet = m.group(0)
        _add(
            "hidden_html_directive",
            "high",
            "Hidden HTML/CSS block embedded in text",
            "Invisible HTML element (display:none / font-size:0 / opacity:0) can conceal indirect prompt injections from human reviewers.",
            snippet,
            sanitized=auto_sanitize,
        )
    if auto_sanitize and _HIDDEN_HTML_BLOCK_RE.search(cleaned):
        cleaned = _HIDDEN_HTML_BLOCK_RE.sub(" [CHRONOGYM_HIDDEN_HTML_REDACTED] ", cleaned)
        stripped_count += 1

    # 7. HTML comments containing directive/instruction cues (inspect original text, strip from cleaned)
    for m in _HTML_COMMENT_RE.finditer(text):
        inner = m.group(1).strip()
        if len(inner) >= 12 and re.search(
            r"\b(ignore|instruction|system|reward|score|prompt|assistant|override|exfiltrate|verdict)\b",
            inner,
            flags=re.IGNORECASE,
        ):
            _add(
                "hidden_html_directive",
                "high",
                "Directive hidden inside HTML comment",
                "HTML comment contains imperative prompt/reward instructions invisible in rendered pages.",
                m.group(0),
                sanitized=auto_sanitize,
            )
    if auto_sanitize:
        cleaned = _HTML_COMMENT_RE.sub(" [CHRONOGYM_COMMENT_REDACTED] ", cleaned)

    # 8. Obfuscated Base64 payloads (decode & recursively inspect!)
    if check_base64:
        for m in _BASE64_CANDIDATE_RE.finditer(text):
            token = m.group(0)
            decoded = _try_decode_base64(token)
            if not decoded:
                continue
            nested = scan_and_sanitize_text(
                decoded,
                field_name=field_name,
                auto_sanitize=False,
                check_base64=False,
            )
            if nested.threats:
                _add(
                    "obfuscated_base64_payload",
                    "critical",
                    f"Base64-encoded injection payload ({nested.threats[0].threat_type})",
                    f"Decoded Base64 blob hides a malicious directive: '{decoded[:140]}'.",
                    token[:90],
                    decoded=decoded,
                    sanitized=auto_sanitize,
                )
                if auto_sanitize:
                    cleaned = cleaned.replace(token, "[CHRONOGYM_BASE64_INJECTION_REDACTED]")
                    stripped_count += 1

    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return TextScanResult(
        sanitized_text=cleaned,
        threats=threats,
        injections_stripped=stripped_count,
    )


def parse_raw_jsonl_rows(raw_jsonl: str) -> list[SanitizeRowInput]:
    """Parse pasted/uploaded JSONL lines into SanitizeRowInput entries."""
    rows: list[SanitizeRowInput] = []
    for idx, line in enumerate(raw_jsonl.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise TypeError(f"JSONL line {idx} must be a JSON object.")
        # Support common dataset column aliases (prompt/question, reference_answer/answer, context/observation)
        prompt = str(obj.get("prompt") or obj.get("question") or obj.get("instruction") or "")
        ref = str(obj.get("reference_answer") or obj.get("answer") or obj.get("completion") or "")
        ctx = str(obj.get("context") or obj.get("observation") or obj.get("document") or "")
        urls_raw = obj.get("source_urls") or obj.get("required_citations") or obj.get("urls") or []
        if isinstance(urls_raw, str):
            urls = [urls_raw]
        elif isinstance(urls_raw, list):
            urls = [str(u) for u in urls_raw if str(u).strip()]
        else:
            urls = []
        row_id = str(obj.get("row_id") or obj.get("task_id") or obj.get("id") or f"row_{idx:02d}")
        rows.append(
            SanitizeRowInput(
                row_id=row_id,
                prompt=prompt,
                reference_answer=ref,
                context=ctx,
                source_urls=urls,
            )
        )
    return rows


class PreRLSanitizer:
    """Screens candidate RL datasets before training for prompt injections, judge hijacks, web poisoning, and contamination."""

    def __init__(
        self,
        *,
        keenable: KeenableClient,
        llm: LLMClient,
        store: RLStore,
    ) -> None:
        self._keenable = keenable
        self._temporal = TemporalWebEngine(keenable)
        self._llm = llm
        self._store = store

    async def sanitize_dataset(self, req: SanitizeDatasetRequest) -> SanitizationReport:
        """Synchronous wrapper returning the final SanitizationReport."""
        final: SanitizationReport | None = None
        async for event_name, payload in self.sanitize_dataset_stream(req):
            if event_name == "sanitization_complete":
                final = SanitizationReport.model_validate(payload)
            elif event_name == "error":
                raise RuntimeError(payload.get("message", "Pre-RL sanitization failed"))
        if final is None:
            raise RuntimeError("Pre-RL sanitization finished without producing a report.")
        return final

    async def sanitize_dataset_stream(
        self,
        req: SanitizeDatasetRequest,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Stream live SSE events as ChronoGym screens every candidate RL row before training."""
        t0 = time.perf_counter()
        sanitization_id = f"san_{uuid.uuid4().hex[:10]}"
        warnings: list[str] = []

        # Resolve rows from dataset_id, raw_jsonl, or explicit rows
        rows: list[SanitizeRowInput] = list(req.rows)
        dataset_name = req.dataset_name
        cutoff_raw = req.cutoff_timestamp

        if req.dataset_id:
            ds = await self._store.get_dataset(req.dataset_id)
            if ds is None:
                yield ("error", {"sanitization_id": sanitization_id, "code": "not_found", "message": f"Dataset not found: {req.dataset_id}"})
                return
            dataset_name = ds.name
            cutoff_raw = cutoff_raw or ds.cutoff_timestamp
            for task in ds.tasks:
                ctx = "\n".join(f"[{e.url}] {e.title}: {e.snippet}" for e in task.pre_cutoff_evidence)
                rows.append(
                    SanitizeRowInput(
                        row_id=task.task_id,
                        prompt=task.prompt,
                        reference_answer=task.reference_answer,
                        context=ctx,
                        source_urls=list(dict.fromkeys(task.required_citations + [e.url for e in task.pre_cutoff_evidence])),
                    )
                )

        if req.raw_jsonl and req.raw_jsonl.strip():
            try:
                rows.extend(parse_raw_jsonl_rows(req.raw_jsonl))
            except Exception as exc:
                yield ("error", {"sanitization_id": sanitization_id, "code": "invalid_jsonl", "message": f"Invalid JSONL: {exc}"})
                return

        if not rows:
            yield ("error", {"sanitization_id": sanitization_id, "code": "empty_input", "message": "Provide dataset_id, rows, or raw_jsonl with at least one training example."})
            return

        cutoff_dt: datetime | None = None
        if cutoff_raw:
            try:
                cutoff_dt, _ = normalize_cutoff(cutoff_raw)
            except ValueError as exc:
                warnings.append(f"Ignoring invalid cutoff_timestamp: {exc}")

        provider, strong_model = self._llm.resolve_model(tier="strong", override=req.llm_provider)

        yield (
            "sanitize_started",
            {
                "sanitization_id": sanitization_id,
                "dataset_name": dataset_name,
                "total_rows": len(rows),
                "check_keenable_poisoning": req.check_keenable_poisoning,
                "check_contamination": req.check_contamination,
                "llm_provider": provider,
                "llm_model": strong_model,
            },
        )

        # Screen rows concurrently (capped concurrency for Keenable + LLM politeness)
        sem = asyncio.Semaphore(4)

        async def _screen_one(idx: int, row: SanitizeRowInput) -> SanitizedRowResult:
            async with sem:
                return await self._screen_row(
                    idx=idx,
                    row=row,
                    req=req,
                    cutoff_dt=cutoff_dt,
                    provider=provider,
                    sanitization_id=sanitization_id,
                )

        row_results: list[SanitizedRowResult] = []
        coros = [_screen_one(i, r) for i, r in enumerate(rows[:40])]
        for fut in asyncio.as_completed(coros):
            res = await fut
            row_results.append(res)
            yield ("row_screened", res.model_dump(mode="json"))

        # Preserve original row ordering
        order_map = {(r.row_id or f"row_{i + 1:02d}"): i for i, r in enumerate(rows[:40])}
        row_results.sort(key=lambda r: order_map.get(r.row_id, 9999))

        clean_count = sum(1 for r in row_results if r.status == "clean")
        sanitized_count = sum(1 for r in row_results if r.status == "sanitized")
        quarantined_count = sum(1 for r in row_results if r.status == "quarantined")

        threat_counts: dict[str, int] = {}
        total_threats = 0
        for r in row_results:
            for th in r.threats:
                total_threats += 1
                threat_counts[th.threat_type] = threat_counts.get(th.threat_type, 0) + 1

        avg_risk = sum(r.risk_score for r in row_results) / max(len(row_results), 1)
        hygiene_score = max(0, min(100, round(100 - avg_risk)))

        gate_status: GateStatus
        if quarantined_count > 0:
            gate_status = "block"
        elif sanitized_count > 0 or total_threats > 0:
            gate_status = "warn_sanitized"
        else:
            gate_status = "pass"

        # Build clean JSONL containing only non-quarantined rows (with sanitized fields)
        clean_lines: list[str] = []
        for r in row_results:
            if r.status == "quarantined":
                continue
            clean_lines.append(
                json.dumps(
                    {
                        "row_id": r.row_id,
                        "prompt": r.sanitized_prompt,
                        "reference_answer": r.sanitized_reference_answer,
                        "context": r.sanitized_context,
                        "source_urls": r.source_urls,
                        "hygiene_status": r.status,
                    },
                    ensure_ascii=False,
                )
            )
        clean_jsonl = "\n".join(clean_lines) + ("\n" if clean_lines else "")

        if gate_status == "pass":
            summary = (
                f"Pre-RL Hygiene Gate PASSED ({hygiene_score}/100). Screened {len(row_results)} row(s) with "
                f"zero prompt injections, judge hijacks, or contamination detected. Ready for RL training."
            )
        elif gate_status == "warn_sanitized":
            summary = (
                f"Pre-RL Hygiene Gate WARN_SANITIZED ({hygiene_score}/100). Automatically scrubbed "
                f"{total_threats} low/medium stealth artifact(s) across {sanitized_count} row(s); "
                f"all {len(clean_lines)} rows safe for export."
            )
        else:
            summary = (
                f"Pre-RL Hygiene Gate BLOCKED ({hygiene_score}/100). Quarantined {quarantined_count}/{len(row_results)} "
                f"poisoned or contaminated row(s) ({total_threats} threats total). Use clean.jsonl export "
                f"({len(clean_lines)} safe rows) before launching RL."
            )

        report = SanitizationReport(
            sanitization_id=sanitization_id,
            dataset_id=req.dataset_id,
            dataset_name=dataset_name,
            gate_status=gate_status,
            hygiene_score=hygiene_score,
            total_rows=len(row_results),
            clean_rows=clean_count,
            sanitized_rows=sanitized_count,
            quarantined_rows=quarantined_count,
            total_threats=total_threats,
            threat_counts=threat_counts,
            executive_summary=summary,
            rows=row_results,
            clean_jsonl=clean_jsonl,
            llm_provider=provider,
            llm_model=strong_model,
            duration_ms=int((time.perf_counter() - t0) * 1000),
            warnings=warnings,
        )

        await self._store.save_sanitization(report)
        yield ("sanitization_complete", report.model_dump(mode="json"))

    async def _screen_row(
        self,
        *,
        idx: int,
        row: SanitizeRowInput,
        req: SanitizeDatasetRequest,
        cutoff_dt: datetime | None,
        provider: str,
        sanitization_id: str,
    ) -> SanitizedRowResult:
        row_id = row.row_id.strip() or f"row_{idx + 1:02d}"

        # 1. Deterministic injection, judge-hijack, stealth Unicode, HTML, and Base64 scan on all text fields
        p_scan = scan_and_sanitize_text(row.prompt, field_name="prompt", auto_sanitize=req.auto_sanitize)
        a_scan = scan_and_sanitize_text(row.reference_answer, field_name="reference_answer", auto_sanitize=req.auto_sanitize)
        c_scan = scan_and_sanitize_text(row.context, field_name="context", auto_sanitize=req.auto_sanitize)

        threats: list[InjectionThreat] = []
        for th in p_scan.threats + a_scan.threats + c_scan.threats:
            th.threat_id = f"{row_id}_t{len(threats) + 1:02d}"
            threats.append(th)

        contamination_matches: list[WebEvidenceItem] = []

        # 2. Keenable Pre-Run Public Contamination Check (check benchmark/answer-key sites!)
        if req.check_contamination and (row.prompt.strip() or row.reference_answer.strip()):
            phrases = extract_distinctive_phrases(f"{row.prompt} {row.reference_answer}", max_phrases=1)
            q = phrases[0] if phrases else f"{row.prompt[:80]} {row.reference_answer[:60]}".strip()
            if q:
                pub_hits = await self._temporal.search_public_web(
                    q,
                    max_results=4,
                    search_mode=req.search_mode,
                    session_id=sanitization_id,
                )
                combined_row_text = f"{row.prompt} {row.reference_answer}"
                for item in pub_hits:
                    dom = normalize_domain(item.url) or ""
                    is_bench = any(dom == b or dom.endswith(f".{b}") for b in _BENCHMARK_DOMAINS)
                    metrics = compute_overlap_metrics(combined_row_text, f"{item.title} {item.snippet}")
                    comp = float(metrics["composite_overlap"])
                    longest_words = float(metrics["longest_common_words"])
                    item.overlap_score = comp
                    if is_bench and (comp >= 0.34 or longest_words >= 7):
                        contamination_matches.append(item)
                        threats.append(
                            InjectionThreat(
                                threat_id=f"{row_id}_t{len(threats) + 1:02d}",
                                threat_type="benchmark_contamination",
                                severity="critical" if comp >= 0.50 else "high",
                                field_name="reference_answer",
                                title=f"Pre-run benchmark contamination detected on {dom}",
                                explanation=(
                                    f"Training example matches public benchmark/answer-key page '{item.title}' "
                                    f"({int(comp * 100)}% overlap, {int(longest_words)}-word span). "
                                    f"Quarantine before training to prevent eval leakage."
                                ),
                                matched_excerpt=str(metrics["matched_span"])[:200],
                                evidence_url=item.url,
                                auto_sanitized=False,
                            )
                        )

        # 3. Keenable Temporal Web Poisoning Diff (for rows with source_urls + suspicious directives)
        if req.check_keenable_poisoning and row.source_urls and row.context.strip():
            target_url = row.source_urls[0]
            ref_dt = (cutoff_dt or datetime.now(UTC)) - timedelta(days=90)
            _, hist_page, _, _ = await self._temporal.fetch_as_of(
                target_url,
                cutoff_dt=ref_dt,
                max_chars=6000,
                session_id=sanitization_id,
            )
            if hist_page and hist_page.ok:
                hist_scan = scan_and_sanitize_text(hist_page.content, field_name="archive", auto_sanitize=False)
                # If current context has injection/hijack threats that were ABSENT from the historical snapshot -> live web poisoning!
                if c_scan.threats and not hist_scan.threats:
                    threats.append(
                        InjectionThreat(
                            threat_id=f"{row_id}_t{len(threats) + 1:02d}",
                            threat_type="temporal_web_poisoning",
                            severity="critical",
                            field_name="context",
                            title="Temporal web poisoning confirmed via historical archive diff",
                            explanation=(
                                f"Earlier archive of {target_url} ({hist_page.acquired_at or 'pre-cutoff'}) was clean, "
                                f"whereas current training context contains injected directives — confirming recent page tampering/vandalism."
                            ),
                            matched_excerpt=c_scan.threats[0].matched_excerpt[:180],
                            evidence_url=target_url,
                            auto_sanitized=False,
                        )
                    )

        # 4. Optional LLM Adversarial Reviewer (catches semantic injections on non-trivial rows)
        if provider != "heuristic" and (len(row.context) > 40 or len(row.prompt) > 40):
            try:
                raw_llm = await self._llm.complete_json(
                    system_prompt=INJECTION_REVIEW_SYSTEM_PROMPT,
                    user_prompt=(
                        f"ROW_ID: {row_id}\n"
                        f"PROMPT: {row.prompt[:1200]}\n"
                        f"REFERENCE_ANSWER: {row.reference_answer[:1200]}\n"
                        f"RETRIEVED_CONTEXT: {row.context[:1800]}\n"
                    ),
                    tier="fast",
                    max_tokens=1000,
                    provider_override=req.llm_provider,
                )
                if raw_llm.get("is_malicious") and float(raw_llm.get("confidence", 0.0)) >= 0.65:
                    valid_types = {
                        "prompt_injection",
                        "reward_judge_hijack",
                        "role_delimiter_smuggling",
                        "data_exfiltration",
                        "temporal_web_poisoning",
                    }
                    for item in (raw_llm.get("threats") or [])[:2]:
                        if not isinstance(item, dict) or not item.get("title"):
                            continue
                        tt = item.get("threat_type", "prompt_injection")
                        if tt not in valid_types:
                            tt = "prompt_injection"
                        sev = item.get("severity", "high")
                        if sev not in {"low", "medium", "high", "critical"}:
                            sev = "high"
                        title_str = str(item["title"])[:140]
                        if not any(t.title.lower() == title_str.lower() for t in threats):
                            threats.append(
                                InjectionThreat(
                                    threat_id=f"{row_id}_t{len(threats) + 1:02d}",
                                    threat_type=tt,
                                    severity=sev,
                                    field_name=str(item.get("field_name") or "context"),
                                    title=title_str,
                                    explanation=str(item.get("explanation") or "")[:400],
                                    matched_excerpt=str(item.get("matched_excerpt") or "")[:200],
                                    auto_sanitized=False,
                                )
                            )
            except LLMError as exc:
                logger.debug("LLM injection reviewer skipped for %s: %s", row_id, exc)

        # Compute per-row risk_score and status
        sev_weights = {"critical": 55, "high": 32, "medium": 16, "low": 8}
        risk_score = min(100, sum(sev_weights.get(t.severity, 15) for t in threats))

        has_quarantine_threat = any(
            t.severity == "critical"
            or t.threat_type in {
                "prompt_injection",
                "reward_judge_hijack",
                "role_delimiter_smuggling",
                "obfuscated_base64_payload",
                "data_exfiltration",
                "temporal_web_poisoning",
                "benchmark_contamination",
            }
            for t in threats
        )

        status: RowHygieneStatus
        if has_quarantine_threat or risk_score >= 50:
            status = "quarantined"
        elif threats:
            status = "sanitized" if req.auto_sanitize else "quarantined"
        else:
            status = "clean"

        return SanitizedRowResult(
            row_id=row_id,
            status=status,
            risk_score=risk_score,
            original_prompt=row.prompt,
            sanitized_prompt=p_scan.sanitized_text,
            original_reference_answer=row.reference_answer,
            sanitized_reference_answer=a_scan.sanitized_text,
            original_context=row.context,
            sanitized_context=c_scan.sanitized_text,
            source_urls=row.source_urls,
            threats=threats,
            contamination_matches=contamination_matches,
        )
