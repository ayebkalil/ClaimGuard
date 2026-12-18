"""Offline tests. No real credentials or API calls needed."""
import unittest
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from src import groq_client


class FallbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        keys = patch.multiple(groq_client, GROQ_API_KEY="primary", GROQ_API_KEY_BACKUP="backup")
        keys.start()
        self.addCleanup(keys.stop)
        self.calls = []

    def simulate(self, request):
        self.calls.append(request.headers["Authorization"])
        if len(self.calls) == 1:
            return httpx.Response(429, headers={"retry-after": "120"}, json={"error": {}})
        return httpx.Response(200, json={"choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ], "model": "test", "id": "test", "created": 1, "object": "chat.completion"})

    def test_langchain_switch_and_recovery(self):
        with patch.object(groq_client, "DefaultHttpxClient",
                          lambda **kw: httpx.Client(transport=httpx.MockTransport(self.simulate), **kw)):
            model = groq_client.groq_chat(max_retries=0)
            with model.http_client:
                self.assertEqual(model.invoke("hello").content, "ok")
                model.invoke("again")
                model.http_client.auth.retry_primary_at = 0
                model.invoke("after cooldown")
        self.assertEqual(self.calls, ["Bearer primary", "Bearer backup", "Bearer backup", "Bearer primary"])

    async def test_async_judge(self):
        http = httpx.AsyncClient(auth=groq_client.GroqFallback(), transport=httpx.MockTransport(self.simulate))
        async with AsyncOpenAI(api_key="primary", base_url="https://api.groq.com/openai/v1",
                               http_client=http, max_retries=0) as judge:
            reply = await judge.chat.completions.create(
                model="test", messages=[{"role": "user", "content": "hello"}])
        self.assertEqual(reply.choices[0].message.content, "ok")
        self.assertEqual(self.calls, ["Bearer primary", "Bearer backup"])

    def test_errors_and_destination(self):
        for status, code, backup, host, expected in [
            (400, "blocked_api_access", "backup", "api.groq.com", 2),
            (400, "invalid_request", "backup", "api.groq.com", 1),
            (401, "invalid_api_key", "backup", "api.groq.com", 1),
            (429, "rate_limit_exceeded", "backup", "api.groq.com", 2),
            (429, "rate_limit_exceeded", "", "api.groq.com", 1),
            (429, "rate_limit_exceeded", "primary", "api.groq.com", 1),
            (429, "rate_limit_exceeded", "backup", "example.org", 1),
        ]:
            def reject(request):
                self.calls.append(request.headers["Authorization"])
                return httpx.Response(status, json={"error": {"code": code}})

            self.calls.clear()
            with patch.object(groq_client, "GROQ_API_KEY_BACKUP", backup):
                with httpx.Client(auth=groq_client.GroqFallback(), transport=httpx.MockTransport(reject)) as client:
                    result = client.post(f"https://{host}/", headers={"Authorization": "Bearer primary"})
            self.assertEqual(result.status_code, status)
            self.assertEqual(self.calls, ["Bearer primary", "Bearer backup"][:expected])
