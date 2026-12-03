"""Unit tests for BoatClient (create sandbox, run command, expose public port)."""

from __future__ import annotations

import httpx
import respx

from app.clients.boat import BoatClient
from app.config import Settings


@respx.mock
async def test_boat_create_run_and_expose_port() -> None:
    respx.post("https://boat.dev/api/v1/sandboxes").mock(
        return_value=httpx.Response(
            200,
            json={"ok": True, "type": "sandbox.created", "sandbox": {"id": "bx_liveverify1"}},
        )
    )
    respx.post("https://boat.dev/api/v1/sandboxes/bx_liveverify1/commands").mock(
        return_value=httpx.Response(
            200,
            json={"ok": True, "exitCode": 0, "stdout": "ok\n"},
        )
    )
    respx.post("https://boat.dev/api/v1/sandboxes/bx_liveverify1/host").mock(
        return_value=httpx.Response(
            200,
            json={"ok": True, "url": "https://bx-liveverify1-8000.boat.dev"},
        )
    )

    settings = Settings(boat_api_key="boat_test_token")
    async with httpx.AsyncClient() as http:
        boat = BoatClient(settings, http_client=http)
        sb = await boat.create_sandbox(name="liveverify-test", ttl_seconds=1800)
        assert sb["id"] == "bx_liveverify1"

        cmd = await boat.run_command("bx_liveverify1", "echo ok")
        assert cmd["exitCode"] == 0

        host = await boat.expose_port("bx_liveverify1", port=8000, public=True)
        assert host["url"] == "https://bx-liveverify1-8000.boat.dev"
