import asyncio
import dataclasses
import json
import unittest
from unittest import mock

import httpx
from fastapi.testclient import TestClient

from codex_gateway import claude_oauth, gemini_cloudcode, server
from codex_gateway.codex_models import parse_models_meta
from codex_gateway.codex_responses import (
    convert_chat_completions_to_codex_responses,
    resolve_codex_effort,
)
from codex_gateway.openai_compat import ChatCompletionRequest

TOOLS = [
    {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
    }
]


def _req(messages, **extra) -> ChatCompletionRequest:
    return ChatCompletionRequest(model="x", messages=messages, **extra)


def _sse_data(body: str) -> list:
    out = []
    for line in body.splitlines():
        if line.startswith("data:"):
            data = line[5:].strip()
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


class EffortTests(unittest.TestCase):
    LEVELS = ("low", "medium", "high", "xhigh", "max", "ultra", "persistent")

    def test_supported_levels_pass_through(self) -> None:
        self.assertEqual(resolve_codex_effort("xhigh", model_efforts=self.LEVELS), "xhigh")
        self.assertEqual(resolve_codex_effort("max", model_efforts=self.LEVELS), "max")

    def test_codex_cli_names_are_translated(self) -> None:
        self.assertEqual(resolve_codex_effort("ultra", model_efforts=self.LEVELS), "max")

    def test_unsupported_levels_clamp(self) -> None:
        self.assertEqual(resolve_codex_effort("none", model_efforts=self.LEVELS), "low")
        self.assertEqual(resolve_codex_effort("max", model_efforts=("low", "medium", "high", "xhigh")), "xhigh")
        self.assertEqual(resolve_codex_effort("bogus", model_efforts=self.LEVELS, default="medium"), "medium")

    def test_lowest_is_the_models_lowest_level(self) -> None:
        self.assertEqual(resolve_codex_effort("lowest", model_efforts=self.LEVELS), "low")
        self.assertEqual(resolve_codex_effort("lowest", model_efforts=("minimal", "low", "high")), "minimal")
        self.assertEqual(resolve_codex_effort("lowest"), "low")

    def test_unknown_model_keeps_the_old_levels(self) -> None:
        self.assertEqual(resolve_codex_effort("xhigh"), "high")
        self.assertEqual(resolve_codex_effort(None), "medium")


class ModelMetaTests(unittest.TestCase):
    def test_parses_instructions_and_levels(self) -> None:
        meta = parse_models_meta(
            {
                "models": [
                    {
                        "slug": "gpt-6.3-astra",
                        "base_instructions": "",
                        "model_messages": {"instructions_template": "You are Codex."},
                        "supported_reasoning_levels": [{"effort": "low"}, {"effort": "xhigh"}],
                        "default_reasoning_level": "medium",
                    },
                    {"slug": "gpt-old", "base_instructions": "Old prompt."},
                ]
            }
        )
        self.assertEqual(meta["gpt-6.3-astra"].instructions, "You are Codex.")
        self.assertEqual(meta["gpt-6.3-astra"].efforts, ("low", "xhigh"))
        self.assertEqual(meta["gpt-6.3-astra"].default_effort, "medium")
        self.assertEqual(meta["gpt-old"].instructions, "Old prompt.")


class CodexRequestTests(unittest.TestCase):
    def convert(self, messages, model="gpt-6.3-astra", **kw):
        return convert_chat_completions_to_codex_responses(
            _req(messages, **kw.pop("extra", {})),
            model_name=model,
            force_stream=True,
            model_instructions="CODEX PROMPT",
            **kw,
        )

    def test_system_messages_become_developer_messages(self) -> None:
        p = self.convert([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}])
        roles = [(i["role"], i["content"][0]["text"]) for i in p["input"]]
        self.assertIn(("developer", "Be brief."), roles)
        self.assertNotIn(("user", "Be brief."), roles)

    def test_new_models_get_instructions_first_in_the_input(self) -> None:
        p = self.convert([{"role": "user", "content": "hi"}])
        self.assertNotIn("instructions", p)
        self.assertEqual(p["input"][0]["role"], "developer")
        self.assertEqual(p["input"][0]["content"][0]["text"], "CODEX PROMPT")

    def test_older_models_keep_top_level_instructions(self) -> None:
        p = self.convert([{"role": "user", "content": "hi"}], model="gpt-6.1-sol")
        self.assertEqual(p["instructions"], "CODEX PROMPT")
        self.assertEqual(p["input"][0]["role"], "user")

    def test_cache_key_follows_the_conversation(self) -> None:
        first = [{"role": "system", "content": "S"}, {"role": "user", "content": "q1"}]
        turn1 = self.convert(first)
        turn2 = self.convert(first + [{"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}])
        other = self.convert([{"role": "system", "content": "S"}, {"role": "user", "content": "different"}])
        self.assertEqual(turn1["prompt_cache_key"], turn2["prompt_cache_key"])
        self.assertNotEqual(turn1["prompt_cache_key"], other["prompt_cache_key"])

    def test_client_cache_key_wins(self) -> None:
        p = self.convert([{"role": "user", "content": "hi"}], extra={"prompt_cache_key": "mine"})
        self.assertEqual(p["prompt_cache_key"], "mine")

    def test_effort_uses_model_levels(self) -> None:
        p = self.convert(
            [{"role": "user", "content": "hi"}],
            reasoning_effort_override="xhigh",
            model_efforts=("low", "medium", "high", "xhigh"),
        )
        self.assertEqual(p["reasoning"]["effort"], "xhigh")


class ClaudeToolTests(unittest.TestCase):
    def test_non_stream_tool_use_becomes_tool_calls(self) -> None:
        calls = claude_oauth._extract_tool_calls_from_anthropic_response(
            {"content": [{"type": "text", "text": "x"}, {"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {"city": "Tokyo"}}]}
        )
        self.assertEqual(calls, [{"id": "tu1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}}])

    def test_stream_tool_use_is_assembled(self) -> None:
        events = [
            {"type": "message_start", "message": {"usage": {"input_tokens": 5}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Checking."}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {}}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '"Tokyo"}'}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
            {"type": "message_stop"},
        ]
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["payload"] = json.loads(request.content)
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

        async def fake_client(name):
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))

        cfg = claude_oauth.ClaudeCliConfig(auth_token="t", base_url="https://example.invalid", default_model=None)

        async def run():
            req = _req([{"role": "user", "content": "weather?"}], tools=TOOLS)
            return [e async for e in claude_oauth.iter_oauth_stream_events(req=req, model_name="claude-x")]

        with mock.patch.object(claude_oauth, "get_async_client", fake_client), mock.patch.object(
            claude_oauth, "get_claude_cli_config", return_value=cfg
        ):
            out = asyncio.run(run())
        self.assertEqual(seen["payload"]["tools"][0]["name"], "get_weather")
        calls = [e["call"] for e in out if e.get("type") == "tool_call"]
        self.assertEqual(calls, [{"id": "tu1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}])


class GeminiToolTests(unittest.TestCase):
    def test_function_calls_become_tool_calls(self) -> None:
        calls = gemini_cloudcode._extract_tool_calls_from_cloudcode_response(
            {"response": {"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]}}]}}
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"], {"name": "get_weather", "arguments": '{"city": "Paris"}'})
        self.assertTrue(calls[0]["id"].startswith("call_"))


class GatewayToolPassThroughTests(unittest.TestCase):
    """The Claude / Gemini API paths keep the client's tools and return the calls."""

    def setUp(self) -> None:
        test_settings = dataclasses.replace(
            server.settings,
            provider="claude",
            bearer_token=None,
            claude_use_oauth_api=True,
            gemini_use_cloudcode_api=True,
            allow_client_model_override=True,
            sse_keepalive_seconds=0,
            log_render_markdown=False,
            rich_logs=False,
        )
        self.patch = mock.patch.object(server, "settings", test_settings)
        self.patch.start()
        self.client = TestClient(server.app)
        self.call = {"id": "tu1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}

    def tearDown(self) -> None:
        self.patch.stop()

    def test_non_stream(self) -> None:
        seen = {}

        async def fake_generate(*, req, model_name):
            seen["tools"] = (req.model_extra or {}).get("tools")
            return "", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, [self.call]

        with mock.patch.object(server, "claude_oauth_generate", fake_generate):
            r = self.client.post(
                "/v1/chat/completions",
                json={"model": "claude-x", "messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS},
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(seen["tools"], TOOLS)
        choice = r.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"], [self.call])

    def test_stream(self) -> None:
        seen = {}

        def fake_events(*, req, model_name):
            seen["tools"] = (req.model_extra or {}).get("tools")

            async def gen():
                yield {"type": "tool_call", "call": self.call}
                yield {"type": "result", "usage": {"input_tokens": 1, "output_tokens": 1}}

            return gen()

        with mock.patch.object(server, "iter_claude_oauth_events", fake_events):
            r = self.client.post(
                "/v1/chat/completions",
                json={"model": "claude-x", "messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS, "stream": True},
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(seen["tools"], TOOLS)
        chunks = _sse_data(r.text)
        tool_deltas = [c["choices"][0]["delta"]["tool_calls"] for c in chunks if isinstance(c, dict) and c["choices"][0]["delta"].get("tool_calls")]
        self.assertEqual(tool_deltas, [[{"index": 0, **self.call}]])
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(chunks[-1], "[DONE]")


if __name__ == "__main__":
    unittest.main()
