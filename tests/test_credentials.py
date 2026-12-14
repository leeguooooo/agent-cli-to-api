import asyncio
import base64
import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx

from codex_gateway import claude_oauth, codex_responses
from codex_gateway.codex_responses import UpstreamHTTPError


def _jwt(exp: float) -> str:
    def b64(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none'})}.{b64({'exp': int(exp)})}.sig"


class CodexRefreshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.home = self.tmp.name
        self.path = Path(self.home) / ".codex" / "auth.json"
        self.path.parent.mkdir(parents=True)
        self.write(
            {
                "OPENAI_API_KEY": None,
                "tokens": {"access_token": "old-access", "refresh_token": "rt-1", "id_token": "id-1", "account_id": "acct"},
                "last_refresh": "2026-01-01T00:00:00Z",
                "extra_field": {"kept": True},
            }
        )
        self.calls: list[str] = []

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write(self, obj) -> None:
        self.path.write_text(json.dumps(obj))

    def read(self) -> dict:
        return json.loads(self.path.read_text())

    def fake_refresh(self, *, delay: float = 0.05, response=None, error: Exception | None = None):
        async def _refresh(*, refresh_token: str, timeout_seconds: int):
            self.calls.append(refresh_token)
            await asyncio.sleep(delay)
            if error is not None:
                raise error
            n = len(self.calls) + 1
            return response or {"access_token": f"access-{n}", "refresh_token": f"rt-{n}", "id_token": f"id-{n}"}

        return mock.patch.object(codex_responses, "_refresh_access_token", _refresh)

    def refresh(self):
        return codex_responses.maybe_refresh_codex_auth(codex_cli_home=self.home, timeout_seconds=5)

    def test_concurrent_refreshes_use_the_token_once(self) -> None:
        async def run():
            return await asyncio.gather(*(self.refresh() for _ in range(5)))

        with self.fake_refresh():
            results = asyncio.run(run())
        self.assertEqual(self.calls, ["rt-1"])
        self.assertEqual({r.access_token for r in results}, {"access-2"})
        data = self.read()
        self.assertEqual(data["tokens"]["refresh_token"], "rt-2")
        self.assertEqual(data["tokens"]["id_token"], "id-2")
        self.assertEqual(data["tokens"]["account_id"], "acct")
        self.assertEqual(data["extra_field"], {"kept": True})
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)

    def test_unreadable_file_is_not_refreshed_or_overwritten(self) -> None:
        self.path.write_text('{"tokens": {"access_token": "half')
        with self.fake_refresh():
            asyncio.run(self.refresh())
        self.assertEqual(self.calls, [])
        self.assertEqual(self.path.read_text(), '{"tokens": {"access_token": "half')

    def test_reused_refresh_token_asks_to_sign_in_again(self) -> None:
        req = httpx.Request("POST", "https://auth.openai.com/oauth/token")
        resp = httpx.Response(400, request=req, text='{"error": "refresh_token_reused"}')
        err = httpx.HTTPStatusError("400", request=req, response=resp)
        with self.fake_refresh(error=err):
            with self.assertRaises(UpstreamHTTPError) as ctx:
                asyncio.run(self.refresh())
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(ctx.exception.error_code, "signin_required")
        self.assertEqual(self.read()["tokens"]["refresh_token"], "rt-1")

    def test_cancelled_request_still_saves_the_new_token(self) -> None:
        async def run():
            task = asyncio.ensure_future(self.refresh())
            await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.2)  # let the shielded refresh finish

        with self.fake_refresh(delay=0.05):
            asyncio.run(run())
        self.assertEqual(self.read()["tokens"]["refresh_token"], "rt-2")

    def test_expiring_access_token_is_refreshed_before_use(self) -> None:
        data = self.read()
        data["tokens"]["access_token"] = _jwt(time.time() + 60)
        self.write(data)
        with self.fake_refresh():
            auth = asyncio.run(codex_responses.load_fresh_codex_auth(codex_cli_home=self.home, timeout_seconds=5))
        self.assertEqual(self.calls, ["rt-1"])
        self.assertEqual(auth.access_token, "access-2")

    def test_failed_early_refresh_keeps_the_current_token(self) -> None:
        data = self.read()
        token = _jwt(time.time() + 60)
        data["tokens"]["access_token"] = token
        self.write(data)
        with self.fake_refresh(error=httpx.ConnectTimeout("timed out")):
            auth = asyncio.run(codex_responses.load_fresh_codex_auth(codex_cli_home=self.home, timeout_seconds=5))
        self.assertEqual(auth.access_token, token)

        async def boom(**kw):
            raise httpx.ReadTimeout("slow")

        with mock.patch.object(codex_responses, "maybe_refresh_codex_auth", boom):
            auth = asyncio.run(codex_responses.load_fresh_codex_auth(codex_cli_home=self.home, timeout_seconds=5))
        self.assertEqual(auth.access_token, token)
        self.assertEqual(self.read()["tokens"]["refresh_token"], "rt-1")

    def test_fresh_access_token_is_left_alone(self) -> None:
        data = self.read()
        data["tokens"]["access_token"] = _jwt(time.time() + 3600)
        self.write(data)
        with self.fake_refresh():
            asyncio.run(codex_responses.load_fresh_codex_auth(codex_cli_home=self.home, timeout_seconds=5))
        self.assertEqual(self.calls, [])


class ClaudeRefreshTests(unittest.TestCase):
    def test_concurrent_refreshes_use_the_token_once(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "claude.json"
            path.write_text(json.dumps({"access_token": "a", "refresh_token": "r1", "expires_at_s": 1, "note": "keep"}))
            calls: list[str] = []

            async def fake(*, refresh_token, oauth_client_id, base_url, timeout_s):
                calls.append(refresh_token)
                await asyncio.sleep(0.05)
                return claude_oauth.ClaudeOAuthCreds("a2", "r2", int(time.time()) + 3600, "Bearer")

            async def run():
                return await asyncio.gather(*(claude_oauth.maybe_refresh_claude_oauth(str(path)) for _ in range(4)))

            with mock.patch.object(claude_oauth, "_refresh_access_token", fake):
                results = asyncio.run(run())
            self.assertEqual(calls, ["r1"])
            self.assertEqual({r.access_token for r in results}, {"a2"})
            data = json.loads(path.read_text())
            self.assertEqual(data["refresh_token"], "r2")
            self.assertEqual(data["note"], "keep")
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
