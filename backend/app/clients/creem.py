"""Async client for CREEM Merchant of Record: Keyless Sandboxes, Customer Credits, and Checkouts."""

from __future__ import annotations

import uuid
from typing import Any

import httpx

from app.config import Settings


class CreemError(Exception):
    """Raised when a CREEM API call fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CreemClient:
    """Integrates LiveVerify with CREEM Customer Credits, Checkouts, and Keyless Sandboxes."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(15.0, connect=8.0),
            headers={"User-Agent": f"{settings.app_name}/0.1"},
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    @property
    def enabled(self) -> bool:
        return self._settings.creem_enabled and bool(self._settings.creem_api_key)

    def _headers(self, api_key: str | None = None) -> dict[str, str]:
        key = api_key or self._settings.creem_api_key
        if not key:
            raise CreemError("CREEM_API_KEY is not configured.", status_code=401)
        return {
            "x-api-key": key,
            "Content-Type": "application/json",
            "User-Agent": f"{self._settings.app_name}/0.1",
        }

    async def create_keyless_sandbox(self) -> dict[str, Any]:
        """Provision a CREEM test sandbox without needing an existing API key."""
        resp = await self._http.post(
            "https://test-api.creem.io/v1/sandboxes",
            headers={
                "Content-Type": "application/json",
                "User-Agent": f"{self._settings.app_name}/0.1",
            },
            json={},
        )
        if resp.status_code >= 400:
            raise CreemError(
                f"CREEM sandbox creation failed ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        return resp.json()

    async def create_product(
        self,
        *,
        name: str,
        price: int,
        currency: str = "USD",
        billing_type: str = "onetime",
        description: str | None = None,
        tax_mode: str = "exclusive",
        tax_category: str = "saas",
    ) -> dict[str, Any]:
        """Create a product (e.g. verification credit pack or subscription) in CREEM."""
        url = f"{self._settings.creem_base_url}/v1/products"
        payload: dict[str, Any] = {
            "name": name,
            "price": price,
            "currency": currency,
            "billing_type": billing_type,
            "tax_mode": tax_mode,
            "tax_category": tax_category,
        }
        if description:
            payload["description"] = description
        resp = await self._http.post(url, headers=self._headers(), json=payload)
        if resp.status_code >= 400:
            raise CreemError(
                f"CREEM create_product failed ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        return resp.json()

    async def create_credit_account(
        self,
        *,
        customer_id: str,
        name: str = "liveverify_credits",
        unit_label: str = "verifications",
    ) -> dict[str, Any]:
        url = f"{self._settings.creem_base_url}/v1/customer-credits/accounts"
        payload = {
            "customer_id": customer_id,
            "name": name,
            "unit_label": unit_label,
        }
        resp = await self._http.post(url, headers=self._headers(), json=payload)
        if resp.status_code >= 400:
            raise CreemError(f"CREEM create_credit_account failed ({resp.status_code}): {resp.text[:300]}", status_code=resp.status_code)
        return resp.json()

    async def get_balance(self, account_id: str) -> dict[str, Any]:
        url = f"{self._settings.creem_base_url}/v1/customer-credits/accounts/{account_id}/balance"
        resp = await self._http.get(url, headers=self._headers())
        if resp.status_code >= 400:
            raise CreemError(f"CREEM get_balance failed ({resp.status_code}): {resp.text[:300]}", status_code=resp.status_code)
        return resp.json()

    async def credit_account(
        self,
        *,
        account_id: str,
        amount: int,
        reference: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        url = f"{self._settings.creem_base_url}/v1/customer-credits/accounts/{account_id}/credit"
        payload = {
            "amount": str(amount),
            "reference": reference,
            "idempotency_key": idempotency_key or f"credit_{uuid.uuid4().hex}",
        }
        resp = await self._http.post(url, headers=self._headers(), json=payload)
        if resp.status_code >= 400:
            raise CreemError(f"CREEM credit failed ({resp.status_code}): {resp.text[:300]}", status_code=resp.status_code)
        return resp.json()

    async def debit_account(
        self,
        *,
        account_id: str,
        amount: int,
        reference: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        url = f"{self._settings.creem_base_url}/v1/customer-credits/accounts/{account_id}/debit"
        payload = {
            "amount": str(amount),
            "reference": reference,
            "idempotency_key": idempotency_key or f"debit_{uuid.uuid4().hex}",
        }
        resp = await self._http.post(url, headers=self._headers(), json=payload)
        if resp.status_code >= 400:
            raise CreemError(f"CREEM debit failed ({resp.status_code}): {resp.text[:300]}", status_code=resp.status_code)
        return resp.json()

    async def create_checkout(
        self,
        *,
        product_id: str | None = None,
        customer_email: str | None = None,
        success_url: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        pid = product_id or self._settings.creem_product_id
        if not pid:
            raise CreemError("product_id is required (or set CREEM_PRODUCT_ID).", status_code=400)
        url = f"{self._settings.creem_base_url}/v1/checkouts"
        payload: dict[str, Any] = {"product_id": pid}
        if customer_email:
            payload["customer"] = {"email": customer_email}
        if success_url:
            payload["success_url"] = success_url
        if metadata:
            payload["metadata"] = metadata
        resp = await self._http.post(url, headers=self._headers(), json=payload)
        if resp.status_code >= 400:
            raise CreemError(f"CREEM create_checkout failed ({resp.status_code}): {resp.text[:300]}", status_code=resp.status_code)
        return resp.json()
