import unittest

from codex_gateway.codex_responses import (
    _convert_openai_tool_choice_for_codex,
    collect_codex_responses_text_and_usage,
)


class ToolChoiceTests(unittest.TestCase):
    def test_named_function_choice_from_openai_client(self):
        choice = {"type": "function", "function": {"name": "assistant_turn"}}
        self.assertEqual(
            _convert_openai_tool_choice_for_codex(choice),
            {"type": "function", "name": "assistant_turn"},
        )

    def test_optional_and_response_choices_pass_through(self):
        for choice in (None, "auto", "none", "required", {"type": "function", "name": "screen_action"}):
            with self.subTest(choice=choice):
                self.assertEqual(_convert_openai_tool_choice_for_codex(choice), choice)


class StreamToolResultTests(unittest.IsolatedAsyncioTestCase):
    async def events(self, complete=True):
        item = {"type": "function_call", "call_id": "fixture-call", "name": "assistant_turn",
                "arguments": '{"action":"reply","reply":"OK"}'}
        yield {"type": "response.output_item.done", "item": item}
        # Duplicate delivery must not execute the same call twice.
        yield {"type": "response.output_item.done", "item": item}
        if complete:
            yield {"type": "response.completed", "response": {"output": [], "usage": {"input_tokens": 2, "output_tokens": 3}}}
        else:
            yield {"type": "gateway.upstream_incomplete", "message": "fixture disconnected"}

    async def test_completion_without_output_retains_finished_tool(self):
        text, usage, calls, images = await collect_codex_responses_text_and_usage(self.events())
        self.assertEqual(text, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "assistant_turn")
        self.assertEqual(usage["total_tokens"], 5)
        self.assertEqual(images, [])

    async def test_uncompleted_stream_cannot_publish_tool(self):
        with self.assertRaisesRegex(RuntimeError, "fixture disconnected"):
            await collect_codex_responses_text_and_usage(self.events(complete=False))


if __name__ == "__main__":
    unittest.main()
