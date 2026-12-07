"""Reliable chat-completion client wrapping mock_llm (default) or live OpenRouter API.

Set environment variable LLM_MODE=live and OPENROUTER_API_KEY=<key> to switch
from the offline mock_llm.py endpoint to the real OpenRouter endpoint without
changing caller code.
"""

import os
import time
import requests
import mock_llm

DEFAULT_MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

STATS = {
    "total_calls": 0,
    "retries_429": 0,
    "last_finish_reason": None,
}


def reset_stats() -> None:
    """Reset client call and retry counters."""
    STATS["total_calls"] = 0
    STATS["retries_429"] = 0
    STATS["last_finish_reason"] = None


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
    *,
    url: str | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    """Call the chat-completion endpoint with exponential-backoff retry on HTTP 429.

    Args:
        messages: Non-empty list of role/content dicts.
        temperature: Sampling temperature.
        max_tokens: Maximum completion tokens requested.
        url: Optional URL override (defaults to mock_llm.URL).
        headers: Optional headers override (built automatically if omitted).

    Returns:
        The assistant message content string on HTTP 200.

    Raises:
        RuntimeError: On HTTP 400, 401, 404 (without retrying), exhausted 429 retries,
            or missing API key in live mode.
    """
    live_mode = os.environ.get("LLM_MODE", "mock").strip().lower() == "live"
    target_url = url if url is not None else mock_llm.URL

    if headers is not None:
        req_headers = dict(headers)
    else:
        if live_mode:
            api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("LLM_MODE=live requires OPENROUTER_API_KEY in the environment.")
        else:
            api_key = os.environ.get("OPENROUTER_API_KEY", "mock-offline-token").strip() or "mock-offline-token"
        req_headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    post_fn = requests.post if live_mode else mock_llm.post

    for attempt in range(MAX_RETRIES + 1):
        STATS["total_calls"] += 1
        resp = post_fn(target_url, headers=req_headers, json=payload, timeout=30)

        if resp.status_code == 200:
            data = resp.json()
            choice = data["choices"][0]
            finish_reason = choice.get("finish_reason")
            STATS["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                print(
                    f"[llm_client] Note: response hit max_tokens={max_tokens} "
                    f"(finish_reason='length')."
                )
            return choice["message"]["content"]

        if resp.status_code == 429:
            if attempt < MAX_RETRIES:
                STATS["retries_429"] += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError(f"Rate limit error (HTTP 429) persisted after {MAX_RETRIES} retries.")

        if resp.status_code in (400, 401, 404):
            raise RuntimeError(f"Non-retryable client/endpoint error HTTP {resp.status_code}: {resp.text}")

        raise RuntimeError(f"Unexpected HTTP {resp.status_code}: {resp.text}")

    raise RuntimeError("Unreachable retry loop exit.")
