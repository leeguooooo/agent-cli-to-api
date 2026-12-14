import dataclasses
import json
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from codex_gateway import server
from codex_gateway.codex_responses import CodexAuth, UpstreamHTTPError

OK_EVENTS = [
    {"type": "response.created"},
    {"type": "response.output_text.delta", "delta": "hi"},
    {
        "type": "response.completed",
        "response": {"usage": {"input_tokens": 10, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 4}}},
    },
]

UNSUPPORTED = json.dumps(
    {"detail": "The 'gpt-old' model is not supported when using Codex with a ChatGPT account."}
)


class FakeUpstream:
    """Stands in for iter_codex_responses_events: one scripted reply per call."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.models: list[str] = []

    def __call__(self, **kwargs):
        self.models.append(kwargs["payload"]["model"])
        reply = self.replies.pop(0)

        async def gen():
            if isinstance(reply, BaseException):
                raise reply
            for evt in reply:
                yield evt

        return gen()


def _sse_data(body: str) -> list:
    out = []
    for block in body.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                data = line[5:].strip()
                out.append(data if data == "[DONE]" else json.loads(data))
    return out


class GatewayStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        test_settings = dataclasses.replace(
            server.settings,
            provider="codex",
            bearer_token=None,
            codex_model="gpt-default",
            allow_client_model_override=True,
            use_codex_responses_api=True,
            codex_model_fallback=True,
            codex_version_override="0.177.0",
            sse_keepalive_seconds=0,
            log_render_markdown=False,
            rich_logs=False,
        )
        self.patches = [
            mock.patch.object(server, "settings", test_settings),
            # No model list known: these tests cover recovery after the backend rejects a model.
            mock.patch.object(server, "is_known_codex_model", return_value=None),
            mock.patch.object(
                server,
                "load_codex_auth",
                return_value=CodexAuth(api_key="k", access_token=None, refresh_token=None, account_id=None, last_refresh=None),
            ),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(server.app)

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()

    def _patch_upstream(self, *replies) -> FakeUpstream:
        fake = FakeUpstream(*replies)
        p = mock.patch.object(server, "iter_codex_responses_events", fake)
        p.start()
        self.addCleanup(p.stop)
        return fake

    def _chat(self, **body):
        body.setdefault("messages", [{"role": "user", "content": "hello"}])
        return self.client.post("/v1/chat/completions", json=body)

    def test_stream_ok_sends_usage_only_when_asked(self) -> None:
        self._patch_upstream(OK_EVENTS, OK_EVENTS)
        plain = _sse_data(self._chat(stream=True).text)
        self.assertFalse(any(isinstance(c, dict) and "usage" in c for c in plain))
        self.assertEqual(plain[-1], "[DONE]")

        with_usage = _sse_data(self._chat(stream=True, stream_options={"include_usage": True}).text)
        usage_chunks = [c for c in with_usage if isinstance(c, dict) and c.get("usage")]
        self.assertEqual(usage_chunks[0]["usage"]["prompt_tokens"], 10)
        self.assertEqual(usage_chunks[0]["choices"], [])

    def test_usage_limit_before_stream_returns_429_with_retry_after(self) -> None:
        body = json.dumps({"error": {"type": "usage_limit_reached", "message": "limit", "resets_in_seconds": 120}})
        self._patch_upstream(UpstreamHTTPError(429, body, {"x-codex-primary-used-percent": "100"}))
        resp = self._chat(stream=True)
        self.assertEqual(resp.status_code, 429)
        self.assertEqual(resp.headers["retry-after"], "120")
        self.assertEqual(resp.headers["x-should-retry"], "false")
        err = resp.json()["error"]
        self.assertEqual(err["type"], "rate_limit_error")
        self.assertEqual(err["code"], "usage_limit_reached")

    def test_failure_mid_stream_is_an_error_event_not_text(self) -> None:
        self._patch_upstream(
            [
                {"type": "response.output_text.delta", "delta": "par"},
                {"type": "response.failed", "response": {"error": {"code": "rate_limit_exceeded", "message": "slow down"}}},
            ]
        )
        chunks = _sse_data(self._chat(stream=True).text)
        errors = [c for c in chunks if isinstance(c, dict) and "error" in c]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["error"]["code"], "rate_limit_exceeded")
        self.assertEqual(errors[0]["error"]["status"], 429)
        # No finish chunk and no [DONE]: the reply must not look complete.
        self.assertNotIn("[DONE]", chunks)
        self.assertFalse(
            any(isinstance(c, dict) and c.get("choices") and c["choices"][0].get("finish_reason") for c in chunks)
        )
        text = "".join(
            c["choices"][0]["delta"].get("content") or ""
            for c in chunks
            if isinstance(c, dict) and c.get("choices")
        )
        self.assertNotIn("slow down", text)

    def test_stream_cut_short_is_an_error(self) -> None:
        self._patch_upstream([{"type": "response.output_text.delta", "delta": "part"}])
        chunks = _sse_data(self._chat(stream=True).text)
        self.assertEqual(chunks[-1]["error"]["code"], "upstream_incomplete")

    def test_unsupported_model_falls_back_and_says_so(self) -> None:
        fake = self._patch_upstream(UpstreamHTTPError(400, UNSUPPORTED), OK_EVENTS)
        resp = self._chat(model="gpt-old", stream=True)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(fake.models, ["gpt-old", "gpt-default"])
        self.assertEqual(resp.headers["x-gateway-model-fallback"], "gpt-old -> gpt-default")
        first = _sse_data(resp.text)[0]
        self.assertEqual(first["model"], "gpt-default")

    def test_unsupported_model_non_stream_reports_real_model(self) -> None:
        self._patch_upstream(UpstreamHTTPError(400, UNSUPPORTED), OK_EVENTS)
        resp = self._chat(model="gpt-old")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["model"], "gpt-default")
        self.assertEqual(resp.headers["x-gateway-model-fallback"], "gpt-old -> gpt-default")

    def test_fallback_header_survives_non_ascii_model_names(self) -> None:
        self._patch_upstream(UpstreamHTTPError(400, UNSUPPORTED), OK_EVENTS, UpstreamHTTPError(400, UNSUPPORTED), OK_EVENTS)
        resp = self._chat(model="模型\nx")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["x-gateway-model-fallback"], "x -> gpt-default")
        resp = self._chat(model="模型", stream=True)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["x-gateway-model-fallback"], "? -> gpt-default")

    def test_unlisted_model_goes_straight_to_default(self) -> None:
        fake = self._patch_upstream(OK_EVENTS, OK_EVENTS)
        with mock.patch.object(server, "is_known_codex_model", return_value=False):
            resp = self._chat(model="gpt-5.5")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["model"], "gpt-default")
            self.assertEqual(resp.headers["x-gateway-model-fallback"], "gpt-5.5 -> gpt-default")
            resp = self._chat(model="gpt-5.5", stream=True)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers["x-gateway-model-fallback"], "gpt-5.5 -> gpt-default")
        self.assertEqual(fake.models, ["gpt-default", "gpt-default"])

    def test_anthropic_reply_with_gateway_headers_has_right_length(self) -> None:
        self._patch_upstream(OK_EVENTS)
        with mock.patch.object(server, "is_known_codex_model", return_value=False):
            resp = self.client.post(
                "/v1/messages",
                json={"model": "claude-sonnet-4-5", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(int(resp.headers["content-length"]), len(resp.content))
        self.assertEqual(resp.json()["model"], "gpt-default")
        self.assertEqual(resp.headers["x-gateway-model-fallback"], "claude-sonnet-4-5 -> gpt-default")

    def test_fallback_off_returns_the_error(self) -> None:
        self._patch_upstream(UpstreamHTTPError(400, UNSUPPORTED))
        with mock.patch.object(server, "settings", dataclasses.replace(server.settings, codex_model_fallback=False)):
            resp = self._chat(model="gpt-old", stream=True)
        self.assertEqual(resp.status_code, 400)

    def test_version_change_retries_same_model(self) -> None:
        fake = self._patch_upstream(UpstreamHTTPError(400, UNSUPPORTED), OK_EVENTS)
        with mock.patch.object(
            server, "settings", dataclasses.replace(server.settings, codex_version_override="")
        ), mock.patch.object(server, "_last_version_recheck", 0.0), mock.patch.object(
            server, "refresh_codex_version", return_value=("0.170.0", "0.177.4")
        ), mock.patch.object(
            server, "refresh_codex_models", new=mock.AsyncMock(return_value=["gpt-old"])
        ):
            resp = self._chat(model="gpt-old", stream=True)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(fake.models, ["gpt-old", "gpt-old"])
        self.assertNotIn("x-gateway-model-fallback", resp.headers)

    def test_403_does_not_spend_refresh_token(self) -> None:
        self._patch_upstream(UpstreamHTTPError(403, json.dumps({"error": {"code": "usage_not_included"}})))
        with mock.patch.object(server, "maybe_refresh_codex_auth", new=mock.AsyncMock()) as refresh:
            resp = self._chat(stream=True)
        self.assertEqual(resp.status_code, 403)
        refresh.assert_not_called()

    def test_anthropic_stream_reports_usage_and_errors(self) -> None:
        self._patch_upstream(
            OK_EVENTS,
            [{"type": "response.failed", "response": {"error": {"code": "server_error", "message": "boom"}}}],
        )
        body = {"model": "claude-x", "max_tokens": 100, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ok = self.client.post("/v1/messages", json=body).text
        delta = [json.loads(l[5:]) for l in ok.splitlines() if l.startswith("data:") and '"message_delta"' in l][0]
        self.assertEqual(delta["usage"], {"input_tokens": 6, "output_tokens": 2, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 0})
        start = [json.loads(l[5:]) for l in ok.splitlines() if l.startswith("data:") and '"message_start"' in l][0]
        self.assertGreater(start["message"]["usage"]["input_tokens"], 0)

        failed = self.client.post("/v1/messages", json=body).text
        self.assertIn("event: error", failed)
        self.assertNotIn("message_stop", failed)

    def test_healthz_names_the_build(self) -> None:
        data = self.client.get("/healthz").json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["version"], server._GATEWAY_VERSION)
        self.assertNotEqual(data["version"], "0.1.0")
        self.assertIn("codex_client_version", data)


if __name__ == "__main__":
    unittest.main()
