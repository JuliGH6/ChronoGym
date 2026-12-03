"""Async client for Boat Cloud Sandboxes (https://boat.dev/api/v1)."""

from __future__ import annotations

import uuid
from typing import Any

import httpx

from app.config import Settings


class BoatError(Exception):
    """Raised when a Boat API request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class BoatClient:
    """Manages Boat Ubuntu VMs for deploying LiveVerify or running isolated verification workers."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = http_client is None
        self._base_url = settings.boat_api_base_url.rstrip("/")
        self._http = http_client or httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0))

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    @property
    def configured(self) -> bool:
        return bool(self._settings.boat_api_key)

    def _headers(self, *, idempotency_key: str | None = None) -> dict[str, str]:
        if not self._settings.boat_api_key:
            raise BoatError("BOAT_API_KEY is not configured.", status_code=401, code="unauthorized")
        headers = {
            "Authorization": f"Bearer {self._settings.boat_api_key}",
            "Content-Type": "application/json",
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        resp = await self._http.request(
            method,
            url,
            headers=self._headers(idempotency_key=idempotency_key),
            json=json_body,
        )
        data: dict[str, Any] = {}
        try:
            data = resp.json()
        except ValueError:
            pass
        if resp.status_code >= 400 or data.get("ok") is False:
            err = data.get("error") if isinstance(data.get("error"), dict) else {}
            code = err.get("code") or data.get("code")
            msg = err.get("message") or data.get("message") or resp.text[:300]
            raise BoatError(
                f"Boat {method} {path} failed ({resp.status_code}): {msg}",
                status_code=resp.status_code,
                code=code,
            )
        return data

    async def get_me(self) -> dict[str, Any]:
        return await self._request("GET", "/me")

    async def list_sandboxes(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/sandboxes")
        return list(data.get("sandboxes") or [])

    async def create_sandbox(
        self,
        *,
        name: str | None = None,
        ttl_seconds: int | None = 3600,
        no_env: bool = True,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"ttlSeconds": ttl_seconds, "noEnv": no_env}
        if name:
            payload["name"] = name
        data = await self._request(
            "POST",
            "/sandboxes",
            json_body=payload,
            idempotency_key=idempotency_key or str(uuid.uuid4()),
        )
        return data.get("sandbox") or data

    async def get_sandbox(self, sandbox_id: str) -> dict[str, Any]:
        data = await self._request("GET", f"/sandboxes/{sandbox_id}")
        return data.get("sandbox") or data

    async def run_command(
        self,
        sandbox_id: str,
        command: str,
        *,
        env: dict[str, str] | None = None,
        detached: bool = False,
        timeout_seconds: int = 180,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "command": command,
            "detached": detached,
        }
        if not detached:
            payload["timeoutSeconds"] = timeout_seconds
        if env:
            payload["env"] = env
        return await self._request("POST", f"/sandboxes/{sandbox_id}/commands", json_body=payload)

    async def expose_port(
        self,
        sandbox_id: str,
        port: int = 8000,
        *,
        public: bool = True,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            f"/sandboxes/{sandbox_id}/host",
            json_body={"port": port, "public": public},
        )

    async def stop_sandbox(self, sandbox_id: str) -> dict[str, Any]:
        return await self._request("POST", f"/sandboxes/{sandbox_id}/stop")
