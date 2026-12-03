"""Time-locked Keenable web retrieval, dual-era search, and lexical fingerprinting utilities."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal

from app.clients.keenable import (
    FetchedPage,
    KeenableClient,
    KeenableError,
    SearchResult,
    TimeMachineUnavailableError,
    normalize_domain,
    to_rfc3339,
)
from app.rl.schemas import WebEvidenceItem

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "were", "have", "has",
        "had", "are", "was", "not", "but", "you", "your", "our", "their", "they",
        "into", "over", "about", "after", "before", "between", "under", "while",
        "where", "when", "which", "what", "who", "how", "why", "will", "would",
        "could", "should", "been", "being", "than", "then", "also", "more", "most",
        "very", "some", "such", "only", "just", "each", "other", "both", "through",
        "during", "based", "using", "according", "report", "answer", "question",
    }
)


def parse_timestamp(raw: str | None) -> datetime | None:
    """Parse RFC 3339 / ISO 8601 / YYYY-MM-DD timestamps into UTC datetime."""
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    # Try full ISO / RFC3339
    candidate = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(candidate)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except ValueError:
        pass
    # Try YYYY-MM-DD prefix
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match:
        try:
            return datetime(
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
                tzinfo=UTC,
            )
        except ValueError:
            return None
    return None


def normalize_cutoff(raw: str) -> tuple[datetime, str]:
    """Parse and normalize a cutoff timestamp to UTC (datetime, rfc3339_str)."""
    dt = parse_timestamp(raw)
    if dt is None:
        raise ValueError(f"Invalid RFC 3339 cutoff timestamp: {raw!r}")
    return dt, to_rfc3339(dt)


def is_after_cutoff(raw_ts: str | None, cutoff_dt: datetime) -> bool:
    """Return True iff raw_ts parses cleanly and is strictly after cutoff_dt."""
    dt = parse_timestamp(raw_ts)
    return dt is not None and dt > cutoff_dt


def extract_years_in_text(text: str) -> list[int]:
    """Return distinct 4-digit years (2000-2035) mentioned in text."""
    return sorted({int(m) for m in re.findall(r"\b(20[0-3]\d)\b", text)})


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric word tokenizer for shingle/overlap comparisons."""
    return re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())


def content_tokens(text: str) -> set[str]:
    """Distinct informative tokens (len >= 3, excluding common stopwords)."""
    return {tok for tok in tokenize(text) if len(tok) >= 3 and tok not in _STOPWORDS}


def build_shingles(text: str, n: int = 4) -> set[tuple[str, ...]]:
    """Build contiguous word n-grams for verbatim / near-verbatim copy detection."""
    toks = tokenize(text)
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def compute_overlap_metrics(answer_text: str, source_text: str) -> dict[str, float | str]:
    """Compute shingle containment, token Jaccard, and longest matched phrase span."""
    ans_toks = tokenize(answer_text)
    src_toks = tokenize(source_text)
    if not ans_toks or not src_toks:
        return {
            "shingle_containment": 0.0,
            "token_overlap": 0.0,
            "longest_common_words": 0.0,
            "composite_overlap": 0.0,
            "matched_span": "",
        }

    # 4-gram shingle containment (what fraction of answer 4-grams appear verbatim in source?)
    n = 4 if len(ans_toks) >= 8 else max(2, min(len(ans_toks), 3))
    ans_shingles = build_shingles(answer_text, n=n)
    src_shingles = build_shingles(source_text, n=n)
    shingle_hits = ans_shingles & src_shingles
    shingle_containment = len(shingle_hits) / max(len(ans_shingles), 1)

    # Informative token recall of answer inside source
    ans_info = content_tokens(answer_text)
    src_info = content_tokens(source_text)
    token_overlap = len(ans_info & src_info) / max(len(ans_info), 1) if ans_info else 0.0

    # Longest contiguous matching token sequence (capped for fast O(N*M) on short texts)
    a_slice = ans_toks[:220]
    s_slice = src_toks[:800]
    best_len = 0
    best_end = 0
    prev = [0] * (len(s_slice) + 1)
    for i, a_tok in enumerate(a_slice, start=1):
        curr = [0] * (len(s_slice) + 1)
        for j, s_tok in enumerate(s_slice, start=1):
            if a_tok == s_tok:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best_len:
                    best_len = val
                    best_end = i
        prev = curr

    matched_span = " ".join(a_slice[best_end - best_len : best_end]) if best_len >= 4 else ""
    span_ratio = min(best_len / 12.0, 1.0) if best_len >= 5 else 0.0

    composite = min(
        1.0,
        0.50 * shingle_containment + 0.30 * span_ratio + 0.20 * token_overlap,
    )
    return {
        "shingle_containment": round(shingle_containment, 4),
        "token_overlap": round(token_overlap, 4),
        "longest_common_words": float(best_len),
        "composite_overlap": round(composite, 4),
        "matched_span": matched_span,
    }


def extract_factual_anchors(text: str) -> list[str]:
    """Extract high-precision factual anchors (prices, percentages, dates, CVE/versions, named numbers)."""
    anchors: list[str] = []
    patterns = [
        r"(?:\$|€|£)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:billion|million|thousand|B|M|K|/mo|/month|/year|per\s+month))?",
        r"\b\d+(?:\.\d+)?%",
        r"\b(?:CVE-\d{4}-\d{4,7}|v\d+\.\d+(?:\.\d+)?)\b",
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+20\d{2}\b",
        r"\bQ[1-4]\s+20\d{2}\b",
        r"\b20\d{2}-\d{2}-\d{2}\b",
        r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b",
        r"\b\d+(?:\.\d+)?\s?(?:billion|million|trillion|GB|TB|tokens|parameters|B\s+parameters|M\s+users)\b",
    ]
    for pat in patterns:
        for match in re.finditer(pat, text, flags=re.IGNORECASE):
            val = re.sub(r"\s+", " ", match.group(0)).strip()
            if val and val.lower() not in {a.lower() for a in anchors}:
                anchors.append(val)
    return anchors[:16]


def extract_distinctive_phrases(text: str, max_phrases: int = 3) -> list[str]:
    """Extract distinctive multi-word clauses from an answer for log-independent public web scanning."""
    sentences = [
        re.sub(r"\s+", " ", s).strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", text)
        if len(s.strip()) >= 28
    ]
    scored: list[tuple[float, str]] = []
    for sent in sentences:
        # Clean markdown/quotes
        clean = re.sub(r"[`*_#>\[\]()]", " ", sent)
        clean = re.sub(r"\s+", " ", clean).strip()
        words = clean.split()
        if len(words) < 6:
            continue
        # Score sentences rich in proper nouns, numbers, or technical terms
        num_hits = len(re.findall(r"\d", clean))
        cap_hits = len(re.findall(r"\b[A-Z][a-zA-Z0-9-]{2,}\b", clean))
        score = num_hits * 1.5 + cap_hits * 1.2 + min(len(words), 18) * 0.2
        phrase = " ".join(words[:14])
        scored.append((score, phrase))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in scored[:max_phrases]]


@dataclass(slots=True)
class TemporalSearchOutput:
    """Result of a time-locked Keenable search."""

    provider: str
    results: list[WebEvidenceItem] = field(default_factory=list)
    leaks_prevented: int = 0
    warnings: list[str] = field(default_factory=list)


class TemporalWebEngine:
    """Wraps KeenableClient to enforce strict temporal boundaries and dual-era web comparison."""

    def __init__(self, keenable: KeenableClient) -> None:
        self._keenable = keenable

    async def search_as_of(
        self,
        query: str,
        *,
        cutoff_dt: datetime,
        max_results: int = 5,
        include_domain: str | None = None,
        allowed_domains: list[str] | None = None,
        blocked_domains: list[str] | None = None,
        enforce_temporal_filter: bool = True,
        search_mode: Literal["realtime", "pro"] = "realtime",
        session_id: str | None = None,
    ) -> TemporalSearchOutput:
        """Search the web strictly as it existed at or before `cutoff_dt`."""
        cutoff_iso = to_rfc3339(cutoff_dt)
        provider = "keenable_time_machine"
        raw_results: list[SearchResult] = []
        warnings: list[str] = []

        # 1. Prefer Keenable Time Machine /v1/time-machine/search when keyed + enabled
        tm_succeeded = False
        try:
            raw_results = await self._keenable.time_machine_search(
                query,
                as_of=cutoff_dt,
                include_domain=include_domain or (allowed_domains[0] if allowed_domains and len(allowed_domains) == 1 else None),
                published_before=cutoff_dt,
                max_results=max_results,
                session_id=session_id,
            )
            tm_succeeded = True
        except TimeMachineUnavailableError as exc:
            warnings.append(
                f"Keenable Time Machine unavailable ({exc.code or 'keyless/EA'}); using Keenable query_time + strict client-side temporal filter."
            )
        except KeenableError as exc:
            warnings.append(f"Keenable Time Machine search error: {exc}; falling back to query_time search.")

        # 2. Fallback to Keenable Search with query_time + published_before
        if not tm_succeeded:
            provider = "keenable_query_time"
            site_filter = include_domain or (
                allowed_domains[0] if allowed_domains and len(allowed_domains) == 1 else None
            )
            try:
                raw_results = await self._keenable.search(
                    query,
                    mode=search_mode,
                    site=site_filter,
                    exclude_domains=blocked_domains or None,
                    published_before=cutoff_iso,
                    query_time=cutoff_iso,
                    max_results=max_results + 3,
                    session_id=session_id,
                )
            except KeenableError as exc:
                warnings.append(f"Keenable pre-cutoff search failed: {exc}")
                return TemporalSearchOutput(provider=provider, results=[], warnings=warnings)

        # 3. Strict domain + post-cutoff leak filter (belt-and-suspenders safety!)
        norm_allowed = {d for item in (allowed_domains or []) if (d := normalize_domain(item))}
        norm_blocked = {d for item in (blocked_domains or []) if (d := normalize_domain(item))}
        if include_domain and (nd := normalize_domain(include_domain)):
            norm_allowed.add(nd)

        filtered: list[WebEvidenceItem] = []
        leaks_prevented = 0
        for item in raw_results:
            dom = normalize_domain(item.url)
            if norm_blocked and dom and any(dom == b or dom.endswith(f".{b}") for b in norm_blocked):
                leaks_prevented += 1
                continue
            if norm_allowed and dom and not any(dom == a or dom.endswith(f".{a}") for a in norm_allowed):
                continue

            if enforce_temporal_filter and (
                is_after_cutoff(item.published_at, cutoff_dt) or is_after_cutoff(item.acquired_at, cutoff_dt)
            ):
                leaks_prevented += 1
                continue

            filtered.append(
                WebEvidenceItem(
                    era="pre_cutoff",
                    provider=provider,
                    url=item.url,
                    title=item.title,
                    snippet=item.snippet,
                    published_at=item.published_at,
                    acquired_at=item.acquired_at,
                )
            )
            if len(filtered) >= max_results:
                break

        return TemporalSearchOutput(
            provider=provider,
            results=filtered,
            leaks_prevented=leaks_prevented,
            warnings=warnings,
        )

    async def fetch_as_of(
        self,
        url: str,
        *,
        cutoff_dt: datetime,
        max_chars: int = 12000,
        session_id: str | None = None,
    ) -> tuple[str, FetchedPage | None, int, list[str]]:
        """Fetch a URL strictly as it existed at or before `cutoff_dt` (Time Machine -> Wayback -> validated Fetch)."""
        warnings: list[str] = []
        leaks_prevented = 0

        # 1. Try Keenable Time Machine /v1/time-machine/fetch
        try:
            pages = await self._keenable.time_machine_fetch(
                [url],
                as_of=cutoff_dt,
                max_chars=max_chars,
                session_id=session_id,
            )
            if pages and pages[0].ok:
                return "keenable_time_machine", pages[0], 0, warnings
        except TimeMachineUnavailableError:
            warnings.append("Time Machine fetch unavailable; checking Wayback historical archive.")
        except KeenableError as exc:
            warnings.append(f"Time Machine fetch failed: {exc}")

        # 2. Try Wayback Machine snapshot strictly at or before cutoff_dt
        from_dt = cutoff_dt - timedelta(days=365 * 2)
        try:
            versions = await self._keenable.wayback_versions(
                url,
                from_dt=from_dt,
                to_dt=cutoff_dt,
                limit=6,
            )
            valid = [v for v in versions if v.archive_url and not is_after_cutoff(v.acquired_at, cutoff_dt)]
            if valid:
                snap = await self._keenable.fetch_wayback_snapshot(
                    valid[0].archive_url or "",
                    acquired_at=valid[0].acquired_at,
                    max_chars=max_chars,
                )
                if snap.ok:
                    return "wayback_archive", snap, 0, warnings
        except Exception as exc:
            logger.debug("Wayback fetch fallback error for %s: %s", url, exc)

        # 3. Last resort: Keenable stored index fetch (`max_age_hours=-1`), rejecting if published_at > cutoff_dt
        try:
            pages = await self._keenable.fetch(
                [url],
                max_chars=max_chars,
                max_age_hours=-1,
                session_id=session_id,
            )
            if pages and pages[0].ok:
                page = pages[0]
                if is_after_cutoff(page.published_at, cutoff_dt) or is_after_cutoff(page.acquired_at, cutoff_dt):
                    leaks_prevented += 1
                    warnings.append(
                        f"Blocked post-cutoff document ({page.published_at or page.acquired_at} > {to_rfc3339(cutoff_dt)})."
                    )
                    return "keenable_stored_blocked", None, leaks_prevented, warnings
                return "keenable_stored_index", page, 0, warnings
        except KeenableError as exc:
            warnings.append(f"Keenable fetch fallback failed: {exc}")

        return "unavailable", None, leaks_prevented, warnings

    async def search_post_cutoff(
        self,
        query: str,
        *,
        cutoff_dt: datetime,
        max_results: int = 5,
        search_mode: Literal["realtime", "pro"] = "realtime",
        session_id: str | None = None,
    ) -> list[WebEvidenceItem]:
        """Search public web pages published AFTER `cutoff_dt` (representing W_{>t})."""
        after_iso = to_rfc3339(cutoff_dt + timedelta(seconds=1))
        try:
            raw = await self._keenable.search(
                query,
                mode=search_mode,
                published_after=after_iso,
                max_results=max_results,
                session_id=session_id,
            )
        except KeenableError as exc:
            logger.warning("Post-cutoff search failed for %r: %s", query, exc)
            return []

        return [
            WebEvidenceItem(
                era="post_cutoff",
                provider="keenable_post_cutoff",
                url=r.url,
                title=r.title,
                snippet=r.snippet,
                published_at=r.published_at,
                acquired_at=r.acquired_at,
            )
            for r in raw
        ]

    async def search_public_web(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_mode: Literal["realtime", "pro"] = "realtime",
        session_id: str | None = None,
    ) -> list[WebEvidenceItem]:
        """Search the full public web (independent of trajectory logs) for solution overlap / contamination."""
        try:
            raw = await self._keenable.search(
                query,
                mode=search_mode,
                max_results=max_results,
                session_id=session_id,
            )
        except KeenableError as exc:
            logger.warning("Public web scan failed for %r: %s", query, exc)
            return []

        return [
            WebEvidenceItem(
                era="public_web",
                provider="keenable_public_scan",
                url=r.url,
                title=r.title,
                snippet=r.snippet,
                published_at=r.published_at,
                acquired_at=r.acquired_at,
            )
            for r in raw
        ]
