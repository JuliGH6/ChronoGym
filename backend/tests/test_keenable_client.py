"""Unit tests for KeenableClient (keyed/keyless Search, Fetch, Time Machine, and Wayback fallback)."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest
import respx

from app.clients.keenable import (
    KeenableClient,
    TimeMachineUnavailableError,
    normalize_domain,
    to_rfc3339,
)
from app.config import Settings


def test_normalize_domain_handles_urls_and_rejects_invalid() -> None:
    assert normalize_domain("https://www.Example.com/pricing?a=1") == "example.com"
    assert normalize_domain("docs.keenable.ai") == "docs.keenable.ai"
    assert normalize_domain("http://localhost:8000") is None
    assert normalize_domain("127.0.0.1") is None


def test_to_rfc3339_utc_format() -> None:
    dt = datetime(2025, 11, 1, 8, 30, 0, tzinfo=UTC)
    assert to_rfc3339(dt) == "2025-11-01T08:30:00Z"


@respx.mock
async def test_keyless_search_uses_public_endpoint_and_title_header() -> None:
    route = respx.post("https://api.keenable.ai/v1/search/public").mock(
        return_value=httpx.Response(
            200,
            json={
                "query": "linear pricing history",
                "mode": "realtime",
                "results": [
                    {
                        "title": "Linear Pricing Review",
                        "url": "https://example-review.com/linear",
                        "snippet": "Linear Standard is $8/user/month.",
                        "published_at": "2026-05-01T00:00:00Z",
                        "acquired_at": "2026-11-20T00:00:00Z",
                    }
                ],
            },
        )
    )

    settings = Settings(keenable_api_key="", keenable_app_title="LiveVerifyTest")
    async with httpx.AsyncClient() as http:
        client = KeenableClient(settings, http_client=http)
        results = await client.search(
            "linear pricing history",
            exclude_domains=["https://www.linear.app/pricing"],
            max_results=3,
        )

    assert route.called
    req = route.calls.last.request
    assert req.headers["X-Keenable-Title"] == "LiveVerifyTest"
    assert "X-API-Key" not in req.headers
    assert len(results) == 1
    assert results[0].url == "https://example-review.com/linear"


@respx.mock
async def test_keyed_fetch_deduplicates_urls_and_nests_params() -> None:
    route = respx.post("https://api.keenable.ai/v1/fetch").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "url": "https://shop.example.com/deal",
                        "title": "Mega Deal",
                        "content": "50% OFF — Was $200, now $100!",
                        "total_chars": 30,
                        "truncated": False,
                        "stale": False,
                    }
                ]
            },
        )
    )

    settings = Settings(keenable_api_key="kn_test_key")
    async with httpx.AsyncClient() as http:
        client = KeenableClient(settings, http_client=http)
        pages = await client.fetch(
            ["https://shop.example.com/deal", "https://shop.example.com/deal"],
            max_chars=10000,
            max_age_hours=0,
        )

    assert route.called
    sent = route.calls.last.request.read().decode()
    assert '"retrieval":{"max_age_hours":0}' in sent.replace(" ", "")
    assert '"content":{"max_chars":10000}' in sent.replace(" ", "")
    assert len(pages) == 1
    assert pages[0].ok
    assert "50% OFF" in pages[0].content


@respx.mock
async def test_time_machine_403_raises_unavailable_error() -> None:
    respx.post("https://api.keenable.ai/v1/time-machine/versions").mock(
        return_value=httpx.Response(
            403,
            json={"error": "Feature not enabled", "code": "time_machine_not_enabled"},
        )
    )

    settings = Settings(keenable_api_key="kn_test_key", keenable_enable_time_machine=True)
    async with httpx.AsyncClient() as http:
        client = KeenableClient(settings, http_client=http)
        with pytest.raises(TimeMachineUnavailableError):
            await client.time_machine_versions("https://shop.example.com/deal")


@respx.mock
async def test_wayback_cdx_parses_versions_newest_first() -> None:
    respx.get("https://web.archive.org/cdx/search/cdx").mock(
        return_value=httpx.Response(
            200,
            json=[
                ["timestamp", "original", "statuscode", "mimetype"],
                ["20250601120000", "https://shop.example.com/deal", "200", "text/html"],
                ["20251101120000", "https://shop.example.com/deal", "200", "text/html"],
            ],
        )
    )

    settings = Settings(keenable_api_key="")
    async with httpx.AsyncClient() as http:
        client = KeenableClient(settings, http_client=http)
        versions = await client.wayback_versions(
            "https://shop.example.com/deal",
            from_dt=datetime(2025, 1, 1, tzinfo=UTC),
            to_dt=datetime(2026, 1, 1, tzinfo=UTC),
        )

    assert len(versions) == 2
    assert versions[0].acquired_at == "2025-11-01T12:00:00Z"
    assert "20251101120000id_" in (versions[0].archive_url or "")
