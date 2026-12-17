"""List models using the selected API's authentication and response format."""

from __future__ import annotations

import time
from typing import Any

import aiohttp


def _models_url(base_url: str, provider: str = "openai") -> str:
    base = base_url.rstrip("/")
    if provider == "anthropic":
        base = base.removesuffix("/messages")
    else:
        base = base.removesuffix("/chat/completions")
    if not base.endswith(("/v1", "/v1beta")):
        base += "/v1beta" if provider == "gemini" else "/v1"
    return base + "/models"


async def probe_provider(
    *, provider: str, base_url: str, api_key: str = "", timeout: float = 12.0,
) -> dict[str, Any]:
    """Probe a model catalog only. No screenshots, tasks or redirect credentials."""
    url = _models_url(base_url, provider)
    headers = {"Accept": "application/json"}
    if provider == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
    if api_key:
        if provider == "anthropic":
            headers["x-api-key"] = api_key
        elif provider == "gemini":
            headers["x-goog-api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.perf_counter()

    def result(ok: bool, status: int, **details: Any) -> dict[str, Any]:
        return {"ok": ok, "status": status, "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "models": [], **details}

    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=6)) as session:
            async with session.get(url, headers=headers, allow_redirects=False) as resp:
                if not 200 <= resp.status < 300:
                    # Untrusted diagnostics may echo credentials.
                    reason = {401: "Invalid API key", 403: "Access denied", 404: "Model list unavailable"}.get(
                        resp.status, "Model list request failed"
                    )
                    return result(False, resp.status, error=f"{reason} (HTTP {resp.status}).")
                data = await resp.json(content_type=None)
    except Exception as exc:  # noqa: BLE001
        return result(False, 0, error=f"Could not read model list ({type(exc).__name__}).")

    raw_list = data.get("models" if provider == "gemini" else "data") if isinstance(data, dict) else data
    if not isinstance(raw_list, list):
        return result(False, 200, error="Unexpected model list. Check the API protocol and base URL.")
    models = set()
    for item in raw_list:
        if isinstance(item, dict):
            item = item.get("name" if provider == "gemini" else "id")
        if isinstance(item, str) and item:
            models.add(item.removeprefix("models/") if provider == "gemini" else item)
    return result(True, 200, models=sorted(models), url=url)
