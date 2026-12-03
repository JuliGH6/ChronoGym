"""Optional headless browser renderer for JS-heavy storefronts and SPAs."""

from __future__ import annotations

import asyncio
import logging
import shutil
from urllib.parse import urlparse

from app.clients.keenable import FetchedPage, strip_html_to_text

logger = logging.getLogger(__name__)

_BROWSER_CANDIDATES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
)


def find_browser_binary() -> str | None:
    for name in _BROWSER_CANDIDATES:
        path = shutil.which(name)
        if path:
            return path
    return None


async def render_page_with_headless_browser(
    url: str,
    *,
    max_chars: int = 35000,
    timeout_seconds: float = 18.0,
) -> FetchedPage | None:
    """Render a JS-heavy webpage using Playwright (if installed) or headless Chrome --dump-dom."""
    # 1) Try Playwright async API if available
    try:
        from playwright.async_api import async_playwright  # type: ignore[import-not-found]

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            try:
                context = await browser.new_context(
                    user_agent=(
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                    )
                )
                page = await context.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_seconds * 1000))
                await page.wait_for_timeout(2500)
                title = (await page.title()) or urlparse(url).netloc
                body_text = await page.evaluate("() => document.body ? document.body.innerText : ''")
                cleaned = "\n".join(
                    line.strip() for line in (body_text or "").splitlines() if line.strip()
                )
                if cleaned:
                    return FetchedPage(
                        url=page.url or url,
                        title=title.strip(),
                        content=cleaned[:max_chars],
                        total_chars=len(cleaned),
                        truncated=len(cleaned) > max_chars,
                    )
            finally:
                await browser.close()
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("Playwright JS render failed for %s: %s", url, exc)

    # 2) Fallback: zero-dependency Chrome/Chromium --headless=new --dump-dom
    binary = find_browser_binary()
    if not binary:
        return None

    cmd = [
        binary,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--virtual-time-budget=5000",
        "--dump-dom",
        url,
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
        if proc.returncode != 0 or not stdout:
            return None
        raw_html = stdout.decode("utf-8", errors="ignore")
        title, text = strip_html_to_text(raw_html)
        if not text.strip():
            return None
        return FetchedPage(
            url=url,
            title=title or urlparse(url).netloc,
            content=text[:max_chars],
            total_chars=len(text),
            truncated=len(text) > max_chars,
        )
    except Exception as exc:
        logger.debug("Headless Chrome --dump-dom failed for %s: %s", url, exc)
        return None
