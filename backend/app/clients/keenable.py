"""Async client for Keenable Search, Fetch, Time Machine, and Wayback historical fallback."""

from __future__ import annotations

import asyncio
import html
import ipaddress
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


class KeenableError(Exception):
    """Base error raised by the Keenable client."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.retryable = retryable


class TimeMachineUnavailableError(KeenableError):
    """Raised when Keenable Time Machine is not enabled or requires an API key."""


@dataclass(slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    published_at: str | None = None
    acquired_at: str | None = None


@dataclass(slots=True)
class FetchedPage:
    url: str
    title: str
    content: str
    published_at: str | None = None
    acquired_at: str | None = None
    author: str | None = None
    total_chars: int = 0
    truncated: bool = False
    stale: bool | None = None
    links: list[dict[str, Any]] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_code is None and bool(self.content.strip())


@dataclass(slots=True)
class VersionEntry:
    acquired_at: str
    archive_url: str | None = None


def normalize_domain(url_or_host: str) -> str | None:
    """Extract a clean registrable host suitable for Keenable site/exclude_domains filters."""
    raw = url_or_host.strip()
    if not raw:
        return None
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower().strip(".")
    if not host or host == "localhost" or "." not in host:
        return None
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass
    if host.startswith("www.") and host.count(".") >= 2:
        host = host[4:]
    return host


def to_rfc3339(dt: datetime) -> str:
    """Format a datetime as UTC RFC 3339 with Z suffix (required by Keenable Time Machine)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    else:
        dt = dt.astimezone(UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def strip_html_to_text(raw_html: str) -> tuple[str, str]:
    """Extract (title, clean_text) from HTML without external parser dependencies."""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.IGNORECASE | re.DOTALL)
    title = html.unescape(re.sub(r"\s+", " ", title_match.group(1))).strip() if title_match else ""
    cleaned = re.sub(
        r"<(script|style|noscript|svg|iframe)[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(r"<(br|p|div|li|tr|h[1-6]|section|article)[^>]*>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    text = "\n".join(line for line in lines if line)
    return title, text


class KeenableClient:
    """Async client for Keenable Search, Fetch, Time Machine, and Wayback archive fallback."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.keenable_timeout_seconds, connect=10.0),
            follow_redirects=True,
            headers={"User-Agent": f"{settings.keenable_app_title}/0.1"},
        )
        self._base_url = settings.keenable_base_url.rstrip("/")

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    @property
    def has_api_key(self) -> bool:
        return bool(self._settings.keenable_api_key)

    def _headers(self, *, keyed: bool, session_id: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if keyed:
            headers["X-API-Key"] = self._settings.keenable_api_key
        else:
            headers["X-Keenable-Title"] = self._settings.keenable_app_title
        if session_id:
            headers["X-Keenable-Session-Id"] = session_id[:128]
        return headers

    async def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        keyed: bool,
        session_id: str | None = None,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        headers = self._headers(keyed=keyed, session_id=session_id)

        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = await self._http.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < max_retries:
                    await asyncio.sleep(0.4 * (2**attempt))
                    continue
                raise KeenableError(f"Network error calling Keenable {path}: {exc}", retryable=True) from exc

            if resp.status_code == 200:
                return resp.json()

            data: dict[str, Any] = {}
            try:
                data = resp.json()
            except ValueError:
                logger.debug("Non-JSON error body from Keenable %s (%s)", path, resp.status_code)

            code = data.get("code")
            message = data.get("message") or data.get("error") or resp.text[:300]
            retryable = bool(data.get("retryable")) or resp.status_code in {429, 500, 502, 503, 504, 529}

            if retryable and attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 0.5 * (2**attempt)
                await asyncio.sleep(min(delay, 3.0))
                continue

            if resp.status_code == 403 and path.startswith("/v1/time-machine"):
                raise TimeMachineUnavailableError(
                    f"Keenable Time Machine unavailable: {message}",
                    status_code=403,
                    code=code or "time_machine_not_enabled",
                    retryable=False,
                )

            raise KeenableError(
                f"Keenable {path} failed ({resp.status_code}): {message}",
                status_code=resp.status_code,
                code=code,
                retryable=retryable,
            )

        raise KeenableError(f"Keenable {path} failed after retries: {last_exc}", retryable=True)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        mode: Literal["realtime", "pro"] | None = None,
        site: str | None = None,
        exclude_domains: list[str] | None = None,
        published_after: str | None = None,
        published_before: str | None = None,
        query_time: str | None = None,
        max_results: int = 5,
        snippet_max_length: int = 1200,
        objective: str | None = None,
        disable_cards: bool = False,
        session_id: str | None = None,
    ) -> list[SearchResult]:
        """Run a Keenable search (uses keyed /v1/search when API key is configured, else keyless /v1/search/public)."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        keyed = self.has_api_key
        path = "/v1/search" if keyed else "/v1/search/public"

        body: dict[str, Any] = {
            "query": cleaned_query,
            "max_results": max(1, min(max_results, 50)),
            "snippet_max_length": max(180, min(snippet_max_length, 10000)),
        }
        chosen_mode = mode or self._settings.keenable_default_search_mode
        if keyed:
            body["mode"] = chosen_mode
        else:
            # Public endpoint supports mode too; pro is default, realtime is fastest
            body["mode"] = chosen_mode

        if site:
            norm_site = normalize_domain(site)
            if norm_site:
                body["site"] = norm_site

        if exclude_domains:
            norm_excluded = sorted({d for item in exclude_domains if (d := normalize_domain(item))})
            if norm_excluded:
                body["exclude_domains"] = norm_excluded

        if published_after:
            body["published_after"] = published_after
        if published_before:
            body["published_before"] = published_before
        if query_time:
            body["query_time"] = query_time
        if objective:
            body["objective"] = objective[:1000]
        if disable_cards:
            body["disable_cards"] = True
        if session_id:
            body["session_id"] = session_id[:128]

        data = await self._post_json(path, body, keyed=keyed, session_id=session_id)
        results: list[SearchResult] = []
        for item in data.get("results", []):
            results.append(
                SearchResult(
                    title=item.get("title") or item.get("url", ""),
                    url=item.get("url", ""),
                    snippet=item.get("snippet") or "",
                    published_at=item.get("published_at"),
                    acquired_at=item.get("acquired_at"),
                )
            )
        return results

    # ------------------------------------------------------------------
    # Fetch
    # ------------------------------------------------------------------

    async def fetch(
        self,
        urls: list[str],
        *,
        max_chars: int = 35000,
        prompt: str | None = None,
        links: int | None = None,
        max_age_hours: float | None = None,
        session_id: str | None = None,
    ) -> list[FetchedPage]:
        """Fetch one or more URLs via Keenable POST /v1/fetch (or /v1/fetch/public)."""
        # Deduplicate while preserving order (Keenable rejects repeated URLs with 400)
        deduped: list[str] = list(dict.fromkeys(u.strip() for u in urls if u.strip()))
        if not deduped:
            return []

        keyed = self.has_api_key
        cap = 20 if keyed else 10
        deduped = deduped[:cap]
        path = "/v1/fetch" if keyed else "/v1/fetch/public"

        content_cfg: dict[str, Any] = {"max_chars": max(1, max_chars)}
        if prompt:
            content_cfg["prompt"] = prompt[:2000]
        if links is not None:
            content_cfg["links"] = max(1, min(links, 1000))

        body: dict[str, Any] = {
            "urls": deduped,
            "content": content_cfg,
        }
        if max_age_hours is not None:
            body["retrieval"] = {"max_age_hours": max_age_hours}

        data = await self._post_json(path, body, keyed=keyed, session_id=session_id)
        pages: list[FetchedPage] = []
        for item in data.get("results", []):
            err = item.get("error")
            if err:
                pages.append(
                    FetchedPage(
                        url=item.get("url", ""),
                        title="",
                        content="",
                        error_code=err.get("code") or str(err.get("status", "fetch_error")),
                        error_message=err.get("message") or err.get("error") or "Failed to fetch URL",
                    )
                )
            else:
                pages.append(
                    FetchedPage(
                        url=item.get("url", ""),
                        title=item.get("title") or "",
                        content=item.get("content") or "",
                        published_at=item.get("published_at"),
                        author=item.get("author"),
                        total_chars=int(item.get("total_chars") or len(item.get("content") or "")),
                        truncated=bool(item.get("truncated", False)),
                        stale=item.get("stale"),
                        links=item.get("links") or [],
                    )
                )
        return pages

    async def direct_fetch_fallback(self, url: str, *, max_chars: int = 35000) -> FetchedPage:
        """Lightweight direct HTTP fallback when Keenable Fetch cannot read a page."""
        try:
            resp = await self._http.get(
                url,
                headers={"Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8"},
            )
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            raw = resp.text
            if "html" in ctype or "<html" in raw[:500].lower():
                title, text = strip_html_to_text(raw)
            else:
                title, text = "", raw.strip()
            total = len(text)
            truncated = total > max_chars
            return FetchedPage(
                url=str(resp.url),
                title=title or urlparse(url).netloc,
                content=text[:max_chars],
                total_chars=total,
                truncated=truncated,
            )
        except Exception as exc:
            return FetchedPage(
                url=url,
                title="",
                content="",
                error_code="direct_fetch_failed",
                error_message=str(exc),
            )

    # ------------------------------------------------------------------
    # Time Machine (/v1/time-machine/*)
    # ------------------------------------------------------------------

    async def time_machine_versions(
        self,
        url: str,
        *,
        from_dt: datetime | None = None,
        to_dt: datetime | None = None,
        collapse: Literal["none", "hour", "day", "week", "month", "year"] = "month",
        limit: int = 24,
        session_id: str | None = None,
    ) -> list[VersionEntry]:
        """List historical captures of a single URL via Keenable Time Machine."""
        if not self.has_api_key or not self._settings.keenable_enable_time_machine:
            raise TimeMachineUnavailableError(
                "Keenable Time Machine requires KEENABLE_API_KEY with Time Machine enabled.",
                code="missing_api_key",
            )

        body: dict[str, Any] = {
            "url": url.strip(),
            "collapse": collapse,
            "limit": max(1, min(limit, 1000)),
        }
        if from_dt is not None:
            body["from"] = to_rfc3339(from_dt)
        if to_dt is not None:
            body["to"] = to_rfc3339(to_dt)
        if session_id:
            body["session_id"] = session_id[:128]

        data = await self._post_json(
            "/v1/time-machine/versions",
            body,
            keyed=True,
            session_id=session_id,
        )
        return [
            VersionEntry(acquired_at=v["acquired_at"])
            for v in data.get("versions", [])
            if v.get("acquired_at")
        ]

    async def time_machine_fetch(
        self,
        urls: list[str],
        *,
        as_of: datetime | str,
        max_chars: int = 25000,
        session_id: str | None = None,
    ) -> list[FetchedPage]:
        """Read stored copies of up to 10 URLs as they existed at or before `as_of`."""
        if not self.has_api_key or not self._settings.keenable_enable_time_machine:
            raise TimeMachineUnavailableError(
                "Keenable Time Machine requires KEENABLE_API_KEY with Time Machine enabled.",
                code="missing_api_key",
            )

        deduped = list(dict.fromkeys(u.strip() for u in urls if u.strip()))[:10]
        if not deduped:
            return []

        as_of_str = to_rfc3339(as_of) if isinstance(as_of, datetime) else as_of
        body: dict[str, Any] = {
            "urls": deduped,
            "as_of": as_of_str,
            "content": {"max_chars": max(1, max_chars)},
        }
        if session_id:
            body["session_id"] = session_id[:128]

        data = await self._post_json(
            "/v1/time-machine/fetch",
            body,
            keyed=True,
            session_id=session_id,
        )
        pages: list[FetchedPage] = []
        for item in data.get("results", []):
            status = item.get("status")
            if status != "ok":
                err = item.get("error") or {}
                pages.append(
                    FetchedPage(
                        url=item.get("url", ""),
                        title="",
                        content="",
                        error_code=err.get("code") or status or "not_captured",
                        error_message=err.get("message") or f"Time Machine status: {status}",
                    )
                )
            else:
                pages.append(
                    FetchedPage(
                        url=item.get("url", ""),
                        title=item.get("title") or "",
                        content=item.get("content") or "",
                        published_at=item.get("published_at"),
                        acquired_at=item.get("acquired_at"),
                        author=item.get("author"),
                        total_chars=int(item.get("total_chars") or len(item.get("content") or "")),
                        truncated=bool(item.get("truncated", False)),
                    )
                )
        return pages

    async def time_machine_search(
        self,
        query: str,
        *,
        as_of: datetime | str,
        include_domain: str | None = None,
        published_after: datetime | str | None = None,
        published_before: datetime | str | None = None,
        max_results: int = 5,
        snippet_max_length: int = 1200,
        session_id: str | None = None,
    ) -> list[SearchResult]:
        """Search the web as Keenable captured it at `as_of`."""
        if not self.has_api_key or not self._settings.keenable_enable_time_machine:
            raise TimeMachineUnavailableError(
                "Keenable Time Machine requires KEENABLE_API_KEY with Time Machine enabled.",
                code="missing_api_key",
            )

        as_of_str = to_rfc3339(as_of) if isinstance(as_of, datetime) else as_of
        body: dict[str, Any] = {
            "query": query.strip(),
            "as_of": as_of_str,
            "max_results": max(1, min(max_results, 50)),
            "snippet_max_length": max(180, min(snippet_max_length, 10000)),
        }
        if include_domain:
            norm = normalize_domain(include_domain)
            if norm:
                body["include_domains"] = [norm]
        if published_after:
            body["published_after"] = (
                to_rfc3339(published_after) if isinstance(published_after, datetime) else published_after
            )
        if published_before:
            body["published_before"] = (
                to_rfc3339(published_before) if isinstance(published_before, datetime) else published_before
            )
        if session_id:
            body["session_id"] = session_id[:128]

        data = await self._post_json(
            "/v1/time-machine/search",
            body,
            keyed=True,
            session_id=session_id,
        )
        return [
            SearchResult(
                title=item.get("title") or item.get("url", ""),
                url=item.get("url", ""),
                snippet=item.get("snippet") or "",
                published_at=item.get("published_at"),
                acquired_at=item.get("acquired_at"),
            )
            for item in data.get("results", [])
        ]

    # ------------------------------------------------------------------
    # Wayback Machine CDX fallback (used only if Time Machine is unavailable)
    # ------------------------------------------------------------------

    async def wayback_versions(
        self,
        url: str,
        *,
        from_dt: datetime,
        to_dt: datetime,
        limit: int = 12,
    ) -> list[VersionEntry]:
        """List historical captures from Internet Archive CDX API."""
        params = {
            "url": url,
            "output": "json",
            "fl": "timestamp,original,statuscode,mimetype",
            "filter": ["statuscode:200", "mimetype:text/html"],
            "collapse": "timestamp:6",  # 1 capture per month (YYYYMM)
            "from": from_dt.strftime("%Y%m%d"),
            "to": to_dt.strftime("%Y%m%d"),
            "limit": str(limit),
        }
        try:
            resp = await self._http.get(
                "https://web.archive.org/cdx/search/cdx",
                params=params,
                timeout=httpx.Timeout(12.0, connect=6.0),
            )
            if resp.status_code != 200:
                return []
            rows = resp.json()
            if not isinstance(rows, list) or len(rows) <= 1:
                return []
            versions: list[VersionEntry] = []
            for row in rows[1:]:
                if not row or len(row) < 2:
                    continue
                ts_raw, orig = row[0], row[1]
                try:
                    dt = datetime.strptime(ts_raw[:14], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
                    iso = to_rfc3339(dt)
                except ValueError:
                    continue
                archive_url = f"https://web.archive.org/web/{ts_raw}id_/{orig}"
                versions.append(VersionEntry(acquired_at=iso, archive_url=archive_url))
            # Return newest first to match Keenable Time Machine ordering
            versions.sort(key=lambda v: v.acquired_at, reverse=True)
            return versions
        except Exception as exc:
            logger.debug("Wayback CDX lookup failed for %s: %s", url, exc)
            return []

    async def fetch_wayback_snapshot(
        self,
        archive_url: str,
        *,
        acquired_at: str,
        max_chars: int = 25000,
    ) -> FetchedPage:
        """Fetch raw archived snapshot text from Wayback Machine."""
        try:
            resp = await self._http.get(
                archive_url,
                timeout=httpx.Timeout(12.0, connect=6.0),
            )
            resp.raise_for_status()
            title, text = strip_html_to_text(resp.text)
            total = len(text)
            return FetchedPage(
                url=archive_url,
                title=title,
                content=text[:max_chars],
                acquired_at=acquired_at,
                total_chars=total,
                truncated=total > max_chars,
            )
        except Exception as exc:
            return FetchedPage(
                url=archive_url,
                title="",
                content="",
                acquired_at=acquired_at,
                error_code="wayback_fetch_failed",
                error_message=str(exc),
            )
