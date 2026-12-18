"""Shared quota fallback for ClaimGuard's Groq and OpenAI-compatible clients."""
import logging
import time

import httpx
from groq import DefaultAsyncHttpxClient, DefaultHttpxClient
from langchain_groq import ChatGroq

from src.config import GROQ_API_KEY, GROQ_API_KEY_BACKUP, GROQ_MODEL_NAME


def quota_error(response):
    if response.status_code in (402, 429):
        return True
    if response.status_code != 400:
        return False
    try:
        code = response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return False
    return code in ("blocked_api_access", "insufficient_quota")


class GroqFallback(httpx.Auth):
    # ClaimGuard uses non-streaming JSON requests. Read the body to check 400 codes.
    requires_response_body = True

    def __init__(self):
        self.retry_primary_at = 0

    def can_switch(self, request):
        return (
            bool(GROQ_API_KEY and GROQ_API_KEY_BACKUP)
            and GROQ_API_KEY != GROQ_API_KEY_BACKUP
            and request.url.scheme == "https" and request.url.host == "api.groq.com"
            and request.url.port in (None, 443)
            and request.headers.get("Authorization") == f"Bearer {GROQ_API_KEY}"
        )

    def auth_flow(self, request):
        if not self.can_switch(request):
            yield request
            return

        if time.monotonic() >= self.retry_primary_at:
            response = yield request
            if not quota_error(response):
                return
            try:
                delay = float(response.headers.get("retry-after", "60"))
            except ValueError:
                delay = 60
            self.retry_primary_at = time.monotonic() + max(1, delay)
            logging.getLogger(__name__).warning("Groq quota reached. Trying the backup key.")

        # Only one switch per request. The SDK handles retries if both are limited.
        request.headers["Authorization"] = f"Bearer {GROQ_API_KEY_BACKUP}"
        yield request


def groq_chat(**options):
    auth = GroqFallback()
    return ChatGroq(
        model=GROQ_MODEL_NAME, temperature=0, api_key=GROQ_API_KEY,
        http_client=DefaultHttpxClient(auth=auth),
        http_async_client=DefaultAsyncHttpxClient(auth=auth),
        **options,
    )
