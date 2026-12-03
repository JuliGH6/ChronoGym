"""Unit tests for CREEM billing client (keyless sandboxes, Customer Credits, and checkouts)."""

from __future__ import annotations

import httpx
import respx

from app.clients.creem import CreemClient
from app.config import Settings


@respx.mock
async def test_creem_keyless_sandbox_and_credits_flow() -> None:
    respx.post("https://test-api.creem.io/v1/sandboxes").mock(
        return_value=httpx.Response(
            200,
            json={
                "store_id": "store_sandbox_123",
                "api_key": "creem_test_abc",
                "claim_token": "claim_xyz",
            },
        )
    )
    respx.post("https://test-api.creem.io/v1/customer-credits/accounts/cca_1/debit").mock(
        return_value=httpx.Response(201, json={"id": "cct_1", "amount": "1"})
    )
    respx.get("https://test-api.creem.io/v1/customer-credits/accounts/cca_1/balance").mock(
        return_value=httpx.Response(200, json={"balance": "9"})
    )

    settings = Settings(creem_enabled=True, creem_test_mode=True, creem_api_key="creem_test_abc")
    async with httpx.AsyncClient() as http:
        creem = CreemClient(settings, http_client=http)
        sandbox = await creem.create_keyless_sandbox()
        assert sandbox["store_id"] == "store_sandbox_123"

        debit = await creem.debit_account(
            account_id="cca_1",
            amount=1,
            reference="lv_report_1",
            idempotency_key="idem_1",
        )
        assert debit["id"] == "cct_1"

        bal = await creem.get_balance("cca_1")
        assert bal["balance"] == "9"
