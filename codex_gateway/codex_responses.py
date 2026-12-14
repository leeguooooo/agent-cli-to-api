from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping
from urllib.parse import urlparse

import httpx

from .credstore import CredentialFileUnreadable, credential_lock, read_json_object, run_shielded, secure_write_json
from .openai_compat import ChatCompletionRequest, ChatMessage

_OAUTH_TOKEN_URL = "https://auth.openai.com/oauth/token"
_OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"

_DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
_DEFAULT_CODEX_VERSION = "0.130.0"
_DEFAULT_CODEX_USER_AGENT = "codex_cli_rs/0.130.0 (Mac OS 26.0.1; arm64) Apple_Terminal/464"
_INSTALLATION_ID = str(uuid.uuid4())
_WEB_SEARCH_CITATION_HINT = (
    "Compatibility instruction: If you use web_search for this request, include a final "
    "Sources section with 3-5 exact clickable source URLs that you actually used. "
    "Do not invent URLs. Omit the Sources section if you did not use web_search."
)
_URL_RE = re.compile(r"https?://[^\s<>()\[\]{}\"']+")


def _parse_json_object(text: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(text)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _error_fields(body: dict[str, Any] | None) -> dict[str, Any]:
    """The inner error object of an OpenAI/Codex style error body."""
    if not isinstance(body, dict):
        return {}
    err = body.get("error")
    if isinstance(err, dict):
        return err
    return body


# Codex error codes that mean "do not retry soon" (the plan's allowance is used up).
_USAGE_LIMIT_CODES = {"usage_limit_reached", "usage_not_included", "rate_limit_exceeded"}


class UpstreamHTTPError(RuntimeError):
    """A non-2xx reply from an upstream API, keeping its status, body and headers.

    `str(e)` keeps the historical "codex responses failed: <status>: <body>" shape, which
    other code matches on.
    """

    def __init__(
        self,
        status_code: int,
        body: str = "",
        headers: Mapping[str, str] | None = None,
        *,
        prefix: str = "codex responses failed",
    ) -> None:
        body = (body or "").strip()
        super().__init__(f"{prefix}: {status_code}: {body}" if body else f"{prefix}: {status_code}")
        self.status_code = int(status_code)
        self.body = body
        self.headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        self.json = _parse_json_object(body)

    @property
    def error_code(self) -> str | None:
        err = _error_fields(self.json)
        for key in ("code", "type"):
            v = err.get(key)
            if isinstance(v, str) and v:
                return v
        return None

    def retry_after_seconds(self) -> int | None:
        return retry_after_seconds(self.headers, self.json)


class UpstreamStreamError(RuntimeError):
    """An error the upstream reported inside a 200 event stream (response.failed, error, cut short)."""

    def __init__(self, message: str, *, status_code: int = 502, code: str | None = None, body: dict | None = None):
        super().__init__(message)
        self.status_code = int(status_code)
        self.error_code = code
        self.headers: dict[str, str] = {}
        self.json = body

    def retry_after_seconds(self) -> int | None:
        return retry_after_seconds({}, self.json)


def retry_after_seconds(headers: Mapping[str, str], body: dict[str, Any] | None) -> int | None:
    """Seconds until a retry makes sense, from Retry-After or Codex's resets_in_seconds / resets_at."""
    ra = (headers or {}).get("retry-after")
    if ra:
        try:
            return max(0, int(float(ra)))
        except ValueError:
            pass
    err = _error_fields(body)
    v = err.get("resets_in_seconds")
    if isinstance(v, (int, float)) and v >= 0:
        return int(v)
    v = err.get("resets_at")
    if isinstance(v, (int, float)) and v > 0:
        return max(0, int(v - time.time()))
    return None


def _status_for_stream_error_code(code: str | None) -> int:
    c = (code or "").lower()
    if c in _USAGE_LIMIT_CODES or "rate_limit" in c or "quota" in c:
        return 429
    if c in {"context_length_exceeded", "invalid_prompt", "invalid_request_error", "model_not_found"}:
        return 400
    if c in {"server_is_overloaded", "overloaded"}:
        return 503
    return 502


def codex_stream_error_from_event(evt: dict[str, Any]) -> UpstreamStreamError | None:
    """Turn a Codex SSE event that reports a failure into an exception, else None."""
    t = evt.get("type")
    if t == "gateway.upstream_incomplete":
        msg = evt.get("message")
        return UpstreamStreamError(
            msg if isinstance(msg, str) and msg else "codex responses stream ended before completion",
            status_code=502,
            code="upstream_incomplete",
        )
    err: dict[str, Any] | None = None
    if t == "response.failed":
        resp = evt.get("response")
        if isinstance(resp, dict) and isinstance(resp.get("error"), dict):
            err = resp["error"]
        else:
            err = {}
    elif t == "error":
        err = evt.get("error") if isinstance(evt.get("error"), dict) else evt
    if err is None:
        return None
    code = err.get("code") if isinstance(err.get("code"), str) else (err.get("type") if isinstance(err.get("type"), str) else None)
    message = err.get("message") if isinstance(err.get("message"), str) and err.get("message") else f"codex response failed ({code or 'unknown error'})"
    return UpstreamStreamError(
        f"codex responses failed: {message}",
        status_code=_status_for_stream_error_code(code),
        code=code,
        body={"error": err},
    )


@dataclass(frozen=True)
class CodexAuth:
    api_key: str | None
    access_token: str | None
    refresh_token: str | None
    account_id: str | None
    last_refresh: str | None


def _auth_json_path(codex_cli_home: str | None) -> Path:
    home = Path(codex_cli_home) if codex_cli_home else Path.home()
    return home / ".codex" / "auth.json"


def load_codex_auth(*, codex_cli_home: str | None) -> CodexAuth:
    path = _auth_json_path(codex_cli_home)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return CodexAuth(api_key=None, access_token=None, refresh_token=None, account_id=None, last_refresh=None)

    api_key = raw.get("OPENAI_API_KEY")
    if not isinstance(api_key, str) or not api_key.strip():
        api_key = None

    tokens = raw.get("tokens") or {}
    if not isinstance(tokens, dict):
        tokens = {}

    def _get_token(name: str) -> str | None:
        val = tokens.get(name)
        if isinstance(val, str) and val.strip():
            return val.strip()
        return None

    last_refresh = raw.get("last_refresh")
    if not isinstance(last_refresh, str) or not last_refresh.strip():
        last_refresh = None

    return CodexAuth(
        api_key=api_key,
        access_token=_get_token("access_token"),
        refresh_token=_get_token("refresh_token"),
        account_id=_get_token("account_id"),
        last_refresh=last_refresh,
    )


async def _refresh_access_token(
    *,
    refresh_token: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        resp = await client.post(
            _OAUTH_TOKEN_URL,
            data={
                "client_id": _OAUTH_CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "scope": "openid profile email",
            },
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        return resp.json()


async def warmup_codex_auth(*, codex_cli_home: str | None) -> dict[str, str | None]:
    """
    Pre-warm Codex auth cache at startup.
    Returns a dict with status info for logging.
    """
    import logging
    _logger = logging.getLogger("uvicorn.error")
    
    t0 = time.time()
    auth = load_codex_auth(codex_cli_home=codex_cli_home)
    token = auth.api_key or auth.access_token
    t1 = time.time()
    
    if token:
        _logger.info("[codex-warmup] auth ready in %dms (has_token=True)", int((t1 - t0) * 1000))
        return {"status": "ready", "has_token": "true"}
    else:
        _logger.warning("[codex-warmup] no auth token found in %dms", int((t1 - t0) * 1000))
        return {"status": "no_token", "has_token": "false"}


def _jwt_exp(token: str | None) -> int | None:
    """The `exp` claim of a JWT access token (no signature check; only for scheduling)."""
    if not token or token.count(".") < 2:
        return None
    try:
        import base64

        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload.encode()).decode("utf-8"))
    except Exception:
        return None
    exp = claims.get("exp") if isinstance(claims, dict) else None
    return int(exp) if isinstance(exp, (int, float)) else None


def codex_access_token_expiring(auth: CodexAuth, *, within_seconds: int = 300) -> bool:
    if auth.api_key or not auth.access_token or not auth.refresh_token:
        return False
    exp = _jwt_exp(auth.access_token)
    return exp is not None and exp <= time.time() + within_seconds


# Refresh failures that a retry can't fix: the user has to sign in again.
_SIGNIN_GONE_MARKERS = ("refresh_token_reused", "refresh_token_expired", "refresh_token_invalidated", "invalid_grant")


async def maybe_refresh_codex_auth(
    *,
    codex_cli_home: str | None,
    timeout_seconds: int,
) -> CodexAuth:
    """Refresh the Codex OAuth tokens in auth.json, safely.

    Serialized in-process and across processes; skipped when another refresh already
    replaced the token we started with; shielded from request cancellation; written
    atomically, keeping every other field. Raises UpstreamHTTPError(401) when the
    refresh token is no longer accepted (sign in again).
    """
    path = _auth_json_path(codex_cli_home)
    seen = load_codex_auth(codex_cli_home=codex_cli_home)
    return await run_shielded(_refresh_codex_auth_locked(path, codex_cli_home, seen, timeout_seconds))


async def _refresh_codex_auth_locked(
    path: Path, codex_cli_home: str | None, seen: CodexAuth, timeout_seconds: int
) -> CodexAuth:
    async with credential_lock(path):
        try:
            raw = read_json_object(path)
        except CredentialFileUnreadable:
            # Possibly mid-write by the Codex CLI. Don't refresh or overwrite it.
            return load_codex_auth(codex_cli_home=codex_cli_home)
        if raw is None:
            return seen
        current = load_codex_auth(codex_cli_home=codex_cli_home)
        if current.access_token != seen.access_token or current.refresh_token != seen.refresh_token:
            # Someone (another request, the Codex CLI) refreshed while we waited.
            return current
        if not current.refresh_token:
            return current

        try:
            token_resp = await _refresh_access_token(
                refresh_token=current.refresh_token, timeout_seconds=timeout_seconds
            )
        except httpx.HTTPStatusError as e:
            body = ""
            with suppress(Exception):
                body = e.response.text
            if any(marker in body for marker in _SIGNIN_GONE_MARKERS):
                raise UpstreamHTTPError(
                    401,
                    json.dumps(
                        {
                            "error": {
                                "code": "signin_required",
                                "message": "Codex sign-in is no longer valid; run `codex login` on the gateway host.",
                            }
                        }
                    ),
                    prefix="codex auth refresh failed",
                ) from e
            return current
        except Exception:
            return current

        access = token_resp.get("access_token")
        if not isinstance(access, str) or not access.strip():
            return current
        refresh = token_resp.get("refresh_token")
        id_token = token_resp.get("id_token")

        # Re-read right before writing so fields another writer added are kept.
        try:
            latest = read_json_object(path) or raw
        except CredentialFileUnreadable:
            latest = raw
        tokens = latest.get("tokens")
        if not isinstance(tokens, dict):
            tokens = {}
        tokens["access_token"] = access.strip()
        if isinstance(refresh, str) and refresh.strip():
            tokens["refresh_token"] = refresh.strip()
        if isinstance(id_token, str) and id_token.strip():
            tokens["id_token"] = id_token.strip()
        latest["tokens"] = tokens
        latest["last_refresh"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            secure_write_json(path, latest)
        except Exception:
            pass
        return load_codex_auth(codex_cli_home=codex_cli_home)


async def load_fresh_codex_auth(*, codex_cli_home: str | None, timeout_seconds: int) -> CodexAuth:
    """auth.json, refreshed first when the access token expires within 5 minutes."""
    auth = load_codex_auth(codex_cli_home=codex_cli_home)
    if codex_access_token_expiring(auth):
        try:
            auth = await maybe_refresh_codex_auth(codex_cli_home=codex_cli_home, timeout_seconds=timeout_seconds)
        except Exception as e:
            # The token is still valid for a few minutes: a failed early refresh (network,
            # 5xx, or a sign-in problem the backend will report as 401) must not fail the
            # request. The next request tries again.
            logging.getLogger("uvicorn.error").warning("codex auth: early refresh failed, using the current token: %s", e)
    return auth


def build_codex_headers(
    *,
    token: str,
    account_id: str | None,
    session_id: str | None = None,
    version: str = _DEFAULT_CODEX_VERSION,
    user_agent: str = _DEFAULT_CODEX_USER_AGENT,
) -> dict[str, str]:
    # Match Codex CLI headers (see CLIProxyAPI applyCodexHeaders).
    sid = session_id or str(uuid.uuid4())
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
        "Accept": "text/event-stream",
        "Connection": "Keep-Alive",
        "version": version,
        "session_id": sid,
        "x-client-request-id": sid,
        "User-Agent": user_agent,
        "originator": "codex_cli_rs",
    }
    if account_id:
        headers["chatgpt-account-id"] = account_id
    return headers


def extract_codex_usage_headers(headers: Mapping[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in headers.items():
        lower = key.lower()
        if lower.startswith("x-codex-") or lower == "x-request-id":
            out[key] = value
    return out


def extract_codex_tool_calls(response: dict[str, Any]) -> list[dict[str, Any]]:
    output = response.get("output")
    if not isinstance(output, list):
        return []

    tool_calls: list[dict[str, Any]] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        func = item.get("function")
        name = None
        arguments = None
        if isinstance(func, dict):
            name = func.get("name")
            arguments = func.get("arguments")
        if item_type in {"tool_call", "function_call"} or (
            isinstance(item.get("call_id"), str) and isinstance(item.get("name"), str)
        ):
            if name is None:
                name = item.get("name")
            if arguments is None:
                arguments = item.get("arguments")
            call_id = item.get("call_id") or item.get("id")
            if not isinstance(call_id, str) or not call_id:
                call_id = f"call_{len(tool_calls) + 1}"
            if not isinstance(name, str) or not name:
                name = "tool"
            if not isinstance(arguments, str):
                try:
                    arguments = json.dumps(arguments or {}, ensure_ascii=False)
                except Exception:
                    arguments = "{}"
            tool_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
    return tool_calls


def _prompt_dir() -> Path:
    return Path(__file__).with_name("codex_instructions")


_INSTRUCTIONS_CACHE: dict[str, str] = {}


def _convert_openai_tool_for_codex(tool: dict[str, Any]) -> dict[str, Any]:
    if tool.get("type") != "function":
        return tool
    func = tool.get("function")
    if not isinstance(func, dict):
        return tool
    name = func.get("name") or tool.get("name")
    if not isinstance(name, str) or not name:
        return tool
    out: dict[str, Any] = {"type": "function", "name": name}
    description = func.get("description")
    if isinstance(description, str) and description:
        out["description"] = description
    parameters = func.get("parameters")
    if isinstance(parameters, dict):
        out["parameters"] = parameters
    strict = func.get("strict")
    if strict is None:
        strict = tool.get("strict")
    if isinstance(strict, bool):
        out["strict"] = strict
    return out


def _convert_openai_tools_for_codex(tools: list[Any]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        converted.append(_convert_openai_tool_for_codex(tool))
    return converted


def _convert_openai_tool_choice_for_codex(choice: Any) -> Any:
    if isinstance(choice, str) and choice in {"auto", "none"}:
        return choice
    if isinstance(choice, dict) and choice.get("type") == "function":
        func = choice.get("function")
        if isinstance(func, dict) and isinstance(func.get("name"), str):
            return {"type": "function", "name": func["name"]}
    return choice


def _extract_openai_tool_calls(message: ChatMessage) -> list[dict[str, Any]]:
    extra = getattr(message, "model_extra", None)
    if not isinstance(extra, dict):
        extra = {}
    tool_calls = extra.get("tool_calls")
    if tool_calls is None:
        function_call = extra.get("function_call")
        if isinstance(function_call, dict):
            tool_calls = [{"type": "function", "function": function_call}]
    if not isinstance(tool_calls, list):
        return []
    return [call for call in tool_calls if isinstance(call, dict)]


def _append_function_calls_from_message(out_input: list[dict[str, Any]], message: ChatMessage) -> None:
    tool_calls = _extract_openai_tool_calls(message)
    if not tool_calls:
        return
    for idx, call in enumerate(tool_calls, start=1):
        call_id = call.get("id") or call.get("call_id") or call.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
            call_id = f"call_{idx}"
        func = call.get("function")
        name = None
        arguments = None
        if isinstance(func, dict):
            name = func.get("name")
            arguments = func.get("arguments")
        if name is None:
            name = call.get("name")
        if arguments is None:
            arguments = call.get("arguments")
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(arguments, str):
            try:
                arguments = json.dumps(arguments or {}, ensure_ascii=False)
            except Exception:
                arguments = "{}"
        out_input.append(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            }
        )


def _extract_tool_call_id_from_message(message: ChatMessage) -> str | None:
    tool_call_id = None
    if isinstance(message.content, dict):
        tool_call_id = message.content.get("tool_call_id") or message.content.get("call_id")
    if tool_call_id is None:
        extra = getattr(message, "model_extra", None)
        if isinstance(extra, dict):
            tool_call_id = extra.get("tool_call_id") or extra.get("call_id")
    if tool_call_id is None and hasattr(message, "tool_call_id"):
        tool_call_id = getattr(message, "tool_call_id")
    if isinstance(tool_call_id, str) and tool_call_id:
        return tool_call_id
    return None


def _load_prompt_file(filename: str) -> str:
    if filename in _INSTRUCTIONS_CACHE:
        return _INSTRUCTIONS_CACHE[filename]
    content = (_prompt_dir() / filename).read_text(encoding="utf-8")
    _INSTRUCTIONS_CACHE[filename] = content
    return content


def codex_instructions_for_model(model_name: str) -> str:
    m = (model_name or "").lower()
    if "codex-max" in m:
        return _load_prompt_file("gpt-5.1-codex-max_prompt.md")
    if "codex" in m:
        return _load_prompt_file("gpt_5_codex_prompt.md")
    if "5.1" in m:
        return _load_prompt_file("gpt_5_1_prompt.md")
    if "5.2" in m:
        return _load_prompt_file("gpt_5_2_prompt.md")
    return _load_prompt_file("prompt.md")


def _content_parts(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, dict):
        return [content]
    if isinstance(content, list):
        return [p for p in content if isinstance(p, dict)]
    return [{"type": "text", "text": str(content)}]


def _codex_input_file_part(part: dict[str, Any]) -> dict[str, Any] | None:
    ptype = part.get("type")
    if ptype == "file":
        source = part.get("file")
        if not isinstance(source, dict):
            return None
    elif ptype == "input_file":
        source = part
    else:
        return None

    out: dict[str, Any] = {"type": "input_file"}
    for key in ("file_id", "file_data", "filename", "file_url"):
        value = source.get(key)
        if isinstance(value, str) and value.strip():
            out[key] = value.strip()
    return out if len(out) > 1 else None


def _web_search_citation_hint_message() -> dict[str, Any]:
    return {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": _WEB_SEARCH_CITATION_HINT}],
    }


_EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Codex CLI's names for backend levels.
_EFFORT_ALIASES = {"ultra": "max"}
_GPT_VERSION_RE = re.compile(r"^gpt-(\d+)(?:\.(\d+))?(?:$|-)")


def _instructions_after_input(model_name: str) -> bool:
    """GPT-6.2 and later read top-level instructions after the input, which keeps them out
    of the cached prefix; Codex sends them as the first input item instead."""
    m = _GPT_VERSION_RE.match((model_name or "").lower())
    if not m:
        return False
    major, minor = int(m.group(1)), int(m.group(2) or 0)
    return major > 6 or (major == 6 and minor >= 2)


def resolve_codex_effort(requested: str | None, *, model_efforts: tuple[str, ...] = (), default: str | None = None) -> str:
    """The reasoning level to send: the requested one if the model takes it, else the closest
    lower level it does take, else the model's default. "lowest" is the model's lowest level."""
    supported = [_EFFORT_ALIASES.get(e, e) for e in model_efforts if _EFFORT_ALIASES.get(e, e) in _EFFORT_ORDER]
    if not supported:
        supported = ["low", "medium", "high"]
    fallback = default if default in supported else ("medium" if "medium" in supported else supported[0])
    effort = _EFFORT_ALIASES.get((requested or "").strip().lower(), (requested or "").strip().lower())
    if effort == "lowest":
        return min(supported, key=_EFFORT_ORDER.index)
    if effort in supported:
        return effort
    if effort in _EFFORT_ORDER:
        rank = _EFFORT_ORDER.index(effort)
        lower = [e for e in supported if _EFFORT_ORDER.index(e) <= rank]
        if lower:
            return max(lower, key=_EFFORT_ORDER.index)
        return min(supported, key=_EFFORT_ORDER.index)
    return fallback


def codex_conversation_key(items: list[dict[str, Any]]) -> str | None:
    """A stable id for a conversation: a hash of how it starts (everything up to and
    including the first user message), which every later turn repeats. Used as the
    prompt cache key so each conversation keeps its own cached prefix."""
    h = hashlib.sha256()
    for item in items:
        h.update(json.dumps(item, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        if item.get("type") == "message" and item.get("role") == "user":
            s = h.hexdigest()
            return f"{s[:8]}-{s[8:12]}-{s[12:16]}-{s[16:20]}-{s[20:32]}"
    return None


def _developer_message(text: str) -> dict[str, Any]:
    return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}


def convert_chat_completions_to_codex_responses(
    req: ChatCompletionRequest,
    *,
    model_name: str,
    force_stream: bool,
    reasoning_effort_override: str | None = None,
    allow_tools: bool = False,
    enable_search: bool = False,
    enable_image_gen: bool = False,
    model_instructions: str | None = None,
    model_efforts: tuple[str, ...] = (),
    model_default_effort: str | None = None,
) -> dict[str, Any]:
    # The instructions Codex itself sends this model (from the /models list), else the
    # bundled prompt for older models.
    instructions = model_instructions or codex_instructions_for_model(model_name)

    out: dict[str, Any] = {
        "model": model_name,
        "stream": bool(force_stream),
        "instructions": instructions,
        "input": [],
        "tools": [],
        "store": False,
        "prompt_cache_key": _INSTALLATION_ID,
        "client_metadata": {"x-codex-installation-id": _INSTALLATION_ID},
        "text": {"verbosity": "low"},
    }

    # Map reasoning.effort (OpenAI chat compat accepts `reasoning_effort`).
    requested_effort: str | None = reasoning_effort_override
    if not requested_effort:
        extra = getattr(req, "model_extra", None) or {}
        if isinstance(extra, dict):
            if isinstance(extra.get("reasoning_effort"), str):
                requested_effort = extra["reasoning_effort"].strip() or None
            reasoning = extra.get("reasoning")
            if requested_effort is None and isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), str):
                requested_effort = reasoning["effort"].strip() or None
    effort = resolve_codex_effort(requested_effort, model_efforts=model_efforts, default=model_default_effort)
    out["reasoning"] = {"effort": effort, "summary": "auto"} if effort != "none" else {"effort": "none"}
    extra = getattr(req, "model_extra", None) or {}
    if allow_tools and isinstance(extra, dict):
        tools = extra.get("tools")
        if isinstance(tools, list) and tools:
            out["tools"] = _convert_openai_tools_for_codex(tools)
        tool_choice = extra.get("tool_choice")
        if tool_choice is not None:
            out["tool_choice"] = _convert_openai_tool_choice_for_codex(tool_choice)
        parallel_tool_calls = extra.get("parallel_tool_calls")
        if parallel_tool_calls is not None:
            out["parallel_tool_calls"] = parallel_tool_calls

    if enable_search:
        tools = out["tools"]
        if isinstance(tools, list) and not any(
            isinstance(tool, dict) and tool.get("type") == "web_search" for tool in tools
        ):
            tools.append({"type": "web_search", "external_web_access": True})

    if enable_image_gen:
        tools = out["tools"]
        if isinstance(tools, list) and not any(
            isinstance(tool, dict) and tool.get("type") == "image_generation" for tool in tools
        ):
            tools.append({"type": "image_generation"})

    if not allow_tools and not enable_search and not enable_image_gen:
        # For proxying chat completions / UI automation, we generally want pure text output.
        # Codex backend can otherwise attempt MCP/tool calls (which are not available here),
        # leading to noisy logs and occasional refusals. Users who need tools should use
        # `codex exec` via this gateway instead.
        out["tool_choice"] = "none"
        out["parallel_tool_calls"] = False
    if effort != "none":
        out["include"] = ["reasoning.encrypted_content"]

    if enable_search:
        out["input"].append(_web_search_citation_hint_message())

    for message in req.messages:
        role = message.role

        if role == "tool":
            # Tool output (function_call_output). Best-effort only.
            tool_call_id = _extract_tool_call_id_from_message(message)
            if not isinstance(tool_call_id, str) or not tool_call_id:
                # If missing, keep as a user message to avoid request rejection.
                role = "user"
            else:
                out["input"].append(
                    {
                        "type": "function_call_output",
                        "call_id": tool_call_id,
                        "output": str(message.content or ""),
                    }
                )
                continue

        # The backend takes developer, not system; both say the same thing.
        if role in {"system", "developer"}:
            role = "developer"

        msg: dict[str, Any] = {"type": "message", "role": role, "content": []}
        parts = _content_parts(message.content)
        for part in parts:
            ptype = part.get("type")
            if ptype == "text" and isinstance(part.get("text"), str):
                msg["content"].append(
                    {
                        "type": ("output_text" if role == "assistant" else "input_text"),
                        "text": part["text"],
                    }
                )
            if ptype in {"image_url", "input_image"} and role == "user":
                image = part.get("image_url")
                url = None
                if isinstance(image, dict) and isinstance(image.get("url"), str):
                    url = image["url"]
                elif isinstance(image, str):
                    url = image
                if isinstance(url, str) and url:
                    msg["content"].append({"type": "input_image", "image_url": url})
            if ptype in {"file", "input_file"} and role == "user":
                file_part = _codex_input_file_part(part)
                if file_part is not None:
                    msg["content"].append(file_part)

        out["input"].append(msg)
        if role == "assistant":
            _append_function_calls_from_message(out["input"], message)

    extra = getattr(req, "model_extra", None) or {}
    client_key = extra.get("prompt_cache_key") if isinstance(extra, dict) else None
    if isinstance(client_key, str) and client_key.strip():
        out["prompt_cache_key"] = client_key.strip()[:128]
    else:
        out["prompt_cache_key"] = codex_conversation_key(out["input"]) or _INSTALLATION_ID

    if _instructions_after_input(model_name):
        out["input"].insert(0, _developer_message(out.pop("instructions")))

    return out


def _has_web_search_call(response: dict[str, Any]) -> bool:
    output = response.get("output")
    if not isinstance(output, list):
        return False
    return any(isinstance(item, dict) and item.get("type") == "web_search_call" for item in output)


def _trim_url_match(url: str) -> str:
    while url and url[-1] in ".,;:!?)]}":
        url = url[:-1]
    return url


def _url_title(url: str) -> str:
    try:
        parsed = urlparse(url)
    except Exception:
        return url
    host = parsed.netloc or url
    if host.startswith("www."):
        host = host[4:]
    return host


def add_synthetic_web_search_citations(response: dict[str, Any]) -> dict[str, Any]:
    """
    ChatGPT Codex backend currently exposes web_search calls but not url_citation
    annotations. When the model prints URLs in text, synthesize compatible
    annotations so Responses clients can still render citations.
    """
    if not _has_web_search_call(response):
        return response

    output = response.get("output")
    if not isinstance(output, list):
        return response

    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "output_text":
                continue
            existing = part.get("annotations")
            if isinstance(existing, list) and existing:
                continue
            text = part.get("text")
            if not isinstance(text, str) or "http" not in text:
                continue

            annotations: list[dict[str, Any]] = []
            for match in _URL_RE.finditer(text):
                raw_url = match.group(0)
                url = _trim_url_match(raw_url)
                if not url:
                    continue
                annotations.append(
                    {
                        "type": "url_citation",
                        "start_index": match.start(),
                        "end_index": match.start() + len(url),
                        "url": url,
                        "title": _url_title(url),
                    }
                )
            if annotations:
                part["annotations"] = annotations

    return response


async def iter_codex_responses_events(
    *,
    base_url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: int,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
    response_headers_cb: Callable[[dict[str, str]], None] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    url = base_url.rstrip("/") + "/responses"
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", url, headers=headers, json=payload, timeout=timeout_seconds) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="ignore")
                raise UpstreamHTTPError(resp.status_code, body, dict(resp.headers))
            if response_headers_cb is not None:
                try:
                    response_headers_cb(dict(resp.headers))
                except Exception:
                    pass

            try:
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    line = line.strip()
                    if not line or line.startswith(":") or line.startswith("event:"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except Exception:
                        continue
                    if isinstance(obj, dict):
                        if event_callback is not None:
                            try:
                                event_callback(obj)
                            except Exception:
                                pass
                        yield obj
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ReadTimeout) as exc:
                yield {
                    "type": "gateway.upstream_incomplete",
                    "message": f"codex responses stream ended before completion: {exc}",
                }


async def collect_codex_responses_text_and_usage(
    events: AsyncIterator[dict[str, Any]],
) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]] | None, list[dict[str, Any]]]:
    chunks: list[str] = []
    usage: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    completed_tool_items: dict[str, dict[str, Any]] = {}
    images: list[dict[str, Any]] = []
    incomplete_message: str | None = None

    completed = False
    async for evt in events:
        t = evt.get("type")
        stream_err = codex_stream_error_from_event(evt)
        if stream_err is not None:
            if t == "gateway.upstream_incomplete" and (chunks or images or completed_tool_items):
                # Keep the historical behaviour of returning what arrived before a cut.
                incomplete_message = str(stream_err)
                break
            raise stream_err
        if t == "keepalive":
            continue
        if t == "response.output_text.delta" and isinstance(evt.get("delta"), str):
            chunks.append(evt["delta"])
        # Some very short responses can arrive only as a final "done" event.
        if t == "response.output_text.done" and not chunks and isinstance(evt.get("text"), str):
            chunks.append(evt["text"])
        if t == "response.output_item.done":
            item = evt.get("item")
            if isinstance(item, dict):
                for call in extract_codex_tool_calls({"output": [item]}):
                    completed_tool_items[call["id"]] = call
            if isinstance(item, dict) and item.get("type") == "image_generation_call":
                b64 = item.get("result")
                if isinstance(b64, str) and b64:
                    images.append(
                        {
                            "id": item.get("id"),
                            "b64_json": b64,
                            "output_format": item.get("output_format") or "png",
                            "size": item.get("size"),
                            "quality": item.get("quality"),
                            "background": item.get("background"),
                            "revised_prompt": item.get("revised_prompt"),
                        }
                    )
        if t == "response.completed":
            resp = evt.get("response") or {}
            u = resp.get("usage") if isinstance(resp, dict) else None
            if isinstance(u, dict):
                prompt_tokens = int(u.get("input_tokens") or 0)
                completion_tokens = int(u.get("output_tokens") or 0)
                usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    # Preserve backend-provided details when available (helps verify reasoning effort).
                    "prompt_tokens_details": u.get("input_tokens_details") if isinstance(u.get("input_tokens_details"), dict) else {},
                    "completion_tokens_details": u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), dict) else {},
                }
            if isinstance(resp, dict):
                parsed = extract_codex_tool_calls(resp)
                if parsed:
                    tool_calls = parsed
                elif completed_tool_items:
                    # Some backend completion events omit output items already
                    # emitted as done. Publish calls only after completion.
                    tool_calls = list(completed_tool_items.values())
            completed = True
            break

    if incomplete_message and not chunks and not images and not tool_calls:
        raise UpstreamStreamError(incomplete_message, status_code=502, code="upstream_incomplete")
    if not completed and not incomplete_message and not chunks and not images and not completed_tool_items:
        raise UpstreamStreamError(
            "codex responses stream ended without a response", status_code=502, code="upstream_incomplete"
        )

    return "".join(chunks), usage, tool_calls, images


async def collect_codex_responses_native_response(
    events: AsyncIterator[dict[str, Any]],
) -> dict[str, Any]:
    output_items: dict[int, dict[str, Any]] = {}

    async for evt in events:
        stream_err = codex_stream_error_from_event(evt)
        if stream_err is not None:
            raise stream_err
        if evt.get("type") in {"response.output_item.added", "response.output_item.done"}:
            item = evt.get("item")
            output_index = evt.get("output_index")
            if isinstance(item, dict) and isinstance(output_index, int):
                output_items[output_index] = item
        if evt.get("type") == "response.completed":
            response = evt.get("response")
            if isinstance(response, dict):
                if output_items:
                    response["output"] = [output_items[index] for index in sorted(output_items)]
                add_synthetic_web_search_citations(response)
                return response
            break

    raise UpstreamStreamError(
        "codex responses failed: missing response.completed payload", status_code=502, code="upstream_incomplete"
    )


async def stream_codex_responses_deltas_with_keepalive(
    *,
    base_url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: int,
    keepalive_seconds: int,
) -> AsyncIterator[dict[str, Any] | None]:
    """
    Yield parsed Codex SSE `data:` JSON objects, with periodic `None` to indicate keepalive ticks.
    """
    q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def _pump() -> None:
        try:
            async for evt in iter_codex_responses_events(
                base_url=base_url,
                headers=headers,
                payload=payload,
                timeout_seconds=timeout_seconds,
            ):
                await q.put(evt)
        except Exception as e:
            await q.put({"_error": str(e)})
        finally:
            await q.put(None)

    task = asyncio.create_task(_pump())
    try:
        while True:
            try:
                item = await asyncio.wait_for(q.get(), timeout=keepalive_seconds)
            except (asyncio.TimeoutError, TimeoutError):
                yield None
                continue
            if item is None:
                break
            yield item
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
