from __future__ import annotations

import asyncio
import base64
import importlib.metadata
import ipaddress
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import aclosing, suppress
from dataclasses import dataclass, field

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from .codex_cli import collect_codex_text_and_usage_from_events, iter_codex_events
from .anthropic_compat import (
    AnthropicCountTokensRequest,
    AnthropicMessagesRequest,
    anthropic_messages_to_chat_request,
    estimate_anthropic_input_tokens,
    openai_chat_completion_to_anthropic_message,
    openai_stream_to_anthropic_events,
)
from .codex_responses import (
    build_codex_headers,
    collect_codex_responses_native_response,
    collect_codex_responses_text_and_usage,
    convert_chat_completions_to_codex_responses,
    extract_codex_usage_headers,
    extract_codex_tool_calls,
    iter_codex_responses_events,
    load_codex_auth,
    load_fresh_codex_auth,
    maybe_refresh_codex_auth,
    warmup_codex_auth,
    UpstreamHTTPError,
    UpstreamStreamError,
    codex_stream_error_from_event,
)
from .codex_models import available_codex_models, codex_model_meta, is_known_codex_model, refresh_codex_models
from .config import refresh_codex_version, settings
from .claude_oauth import generate_oauth as claude_oauth_generate
from .claude_oauth import iter_oauth_stream_events as iter_claude_oauth_events
from .gemini_cloudcode import generate_cloudcode as gemini_cloudcode_generate
from .gemini_cloudcode import iter_cloudcode_stream_events as iter_gemini_cloudcode_events
from .gemini_cloudcode import warmup_gemini_caches
from .http_client import (
    aclose_all as _aclose_http_clients,
    get_async_client,
    request_json_with_retries,
)
from .openai_compat import (
    ChatCompletionRequest,
    ChatMessage,
    ChatCompletionRequestCompat,
    EmbeddingsRequest,
    ErrorResponse,
    ResponsesRequest,
    compat_chat_request_to_chat_request,
    extract_file_inputs,
    extract_image_urls,
    messages_to_prompt,
    normalize_message_content,
    RequestInputError,
    responses_request_to_chat_request,
)
from .stream_json_cli import (
    TextAssembler,
    extract_claude_delta,
    extract_cursor_agent_delta,
    extract_gemini_delta,
    extract_usage_from_claude_result,
    extract_usage_from_gemini_result,
    iter_stream_json_events,
)

def _gateway_version() -> str:
    # The checkout's pyproject is the truth for a source install; package metadata can
    # lag until the environment is re-synced.
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    try:
        import tomllib

        with open(os.path.join(root, "pyproject.toml"), "rb") as fh:
            v = tomllib.load(fh).get("project", {}).get("version")
        if isinstance(v, str) and v:
            return v
    except Exception:
        pass
    try:
        return importlib.metadata.version("agent-cli-to-api")
    except Exception:
        return "unknown"


def _gateway_git_sha() -> str | None:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    try:
        out = subprocess.run(
            ["git", "-C", root, "rev-parse", "--short", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except Exception:
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and sha else None


_GATEWAY_VERSION = _gateway_version()
_GATEWAY_GIT_SHA = _gateway_git_sha()

app = FastAPI(title="agent-cli-to-api", version=_GATEWAY_VERSION)
logger = logging.getLogger("uvicorn.error")

# Ensure logger always outputs to stderr (uvicorn may not configure handlers in non-TTY / launchd).
if not logger.handlers:
    _stderr_handler = logging.StreamHandler(sys.stderr)
    _stderr_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(_stderr_handler)
    logger.setLevel(logging.DEBUG)


def _get_rich_console():
    """Get or create a shared Rich Console that always outputs color, even in non-TTY (launchd)."""
    global _RICH_CONSOLE
    if _RICH_CONSOLE is None:
        try:
            from rich.console import Console
            import sys as _sys
            _is_real_tty = _sys.stderr.isatty()
            # Real TTY: auto-detect width. Non-TTY (launchd log file):
            # force colors but don't set width — we'll avoid fixed-width
            # panels and use flowing colored text instead.
            _RICH_CONSOLE = Console(
                stderr=True,
                force_terminal=True,
                **({}  if _is_real_tty else {"no_color": False}),
            )
            _RICH_CONSOLE._is_real_tty = _is_real_tty  # stash for format decisions
        except Exception:
            return None
    return _RICH_CONSOLE

if settings.cors_origins.strip():
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )


_banned_ips: dict[str, float] = {}


def _valid_ip(raw: str | None) -> str | None:
    if not raw:
        return None
    candidate = raw.strip()
    if not candidate:
        return None
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


def _request_client_ip(request: Request) -> str:
    if settings.trust_proxy_headers:
        forwarded_for = request.headers.get("x-forwarded-for")
        if forwarded_for:
            for part in forwarded_for.split(","):
                ip = _valid_ip(part)
                if ip:
                    return ip
        real_ip = _valid_ip(request.headers.get("x-real-ip"))
        if real_ip:
            return real_ip

    host = request.client.host if request.client else None
    return _valid_ip(host) or (host or "unknown")


def _is_suspicious_path(path: str) -> bool:
    prefixes = [p.strip() for p in settings.suspicious_path_prefixes if p.strip()]
    return any(path.startswith(prefix) for prefix in prefixes)


def _is_ip_banned(ip: str, now: float) -> bool:
    banned_until = _banned_ips.get(ip)
    if banned_until is None:
        return False
    if banned_until <= now:
        _banned_ips.pop(ip, None)
        return False
    return True


def _ban_ip(ip: str, now: float) -> None:
    duration = max(settings.ban_duration_seconds, 0)
    if duration <= 0:
        return
    _banned_ips[ip] = now + duration


def _audit_failed_request(resp_id: str, request: Request, req: ChatCompletionRequest, prompt: str) -> None:
    if not settings.audit_failed_requests:
        return
    max_chars = max(settings.audit_failed_request_chars, 0)
    if max_chars == 0:
        return
    logger.warning(
        "[%s] failed_request_audit ip=%s path=%s model=%s stream=%s prompt_chars=%d prompt_excerpt:\n%s",
        resp_id,
        _request_client_ip(request),
        request.url.path,
        req.model,
        req.stream,
        len(prompt),
        _truncate_for_log(prompt, max_chars),
    )


def _audit_statuses() -> set[int]:
    out: set[int] = set()
    for raw in settings.audit_request_header_statuses:
        try:
            out.add(int(str(raw).strip()))
        except ValueError:
            continue
    return out


def _should_audit_request_headers(path: str, status_code: int) -> bool:
    if not settings.audit_request_headers:
        return False
    if status_code not in _audit_statuses():
        return False
    prefixes = [p.strip() for p in settings.audit_request_header_prefixes if p.strip()]
    return any(path.startswith(prefix) for prefix in prefixes)


def _safe_header_value(name: str, value: str) -> str:
    sensitive = {"authorization", "cookie", "set-cookie", "x-api-key", "api-key", "proxy-authorization"}
    if settings.audit_redact_headers and name.lower() in sensitive:
        return "<redacted>"
    limit = 500
    return value if len(value) <= limit else f"{value[:limit]}... (truncated, {len(value)} chars total)"


def _audit_request_headers(request: Request, client_ip: str, status_code: int) -> None:
    if not _should_audit_request_headers(request.url.path, status_code):
        return
    allowed = {h.strip().lower() for h in settings.audit_request_header_names if h.strip()}
    audit_all = "*" in allowed
    headers: dict[str, str] = {}
    for name, value in request.headers.items():
        lname = name.lower()
        if audit_all or lname in allowed:
            headers[lname] = _safe_header_value(lname, value)
    query = request.url.query
    print(
        (
            f"[security] request_headers ip={client_ip} status={status_code} "
            f"method={request.method} path={request.url.path} "
            f"query={query if len(query) <= 500 else f'{query[:500]}... (truncated, {len(query)} chars total)'} "
            f"headers={json.dumps(headers, ensure_ascii=False, sort_keys=True)}"
        ),
        file=sys.stderr,
        flush=True,
    )


@app.middleware("http")
async def _log_requests(request: Request, call_next):
    start = time.time()
    client_ip = _request_client_ip(request)
    if settings.ban_suspicious_paths:
        if _is_ip_banned(client_ip, start):
            response = JSONResponse(status_code=403, content={"detail": "Forbidden"})
        elif _is_suspicious_path(request.url.path):
            _ban_ip(client_ip, start)
            logger.warning("[security] banned ip=%s path=%s", client_ip, request.url.path)
            response = JSONResponse(status_code=403, content={"detail": "Forbidden"})
        else:
            response = await call_next(request)
    else:
        response = await call_next(request)
    _audit_request_headers(request, client_ip, response.status_code)
    duration = (time.time() - start) * 1000
    print(
        f"[request] {request.method} {request.url.path} {response.status_code} {duration:.0f}ms ip={client_ip}",
        file=sys.stderr,
        flush=True,
    )
    return response


_semaphore = None
_active_requests = 0  # Track current concurrent requests


def _get_semaphore():
    global _semaphore
    if _semaphore is None:
        import asyncio

        _semaphore = asyncio.Semaphore(settings.max_concurrency)
    return _semaphore


def _get_active_requests() -> int:
    """Get current number of active requests."""
    return _active_requests


@app.exception_handler(RequestValidationError)
async def _handle_request_validation_error(request: Request, exc: RequestValidationError):
    detail = ""
    try:
        detail = json.dumps(exc.errors(), ensure_ascii=False)
    except Exception:
        detail = str(exc)

    body = getattr(exc, "body", None)
    if body is None:
        body_text = ""
    else:
        try:
            if isinstance(body, (bytes, bytearray)):
                body_text = body.decode(errors="ignore")
            else:
                body_text = json.dumps(body, ensure_ascii=False)
        except Exception:
            body_text = str(body)

    logger.error(
        "[validation] status=422 method=%s path=%s detail=%s body=%s",
        request.method,
        request.url.path,
        _truncate_for_log(detail),
        _truncate_for_log(body_text),
    )
    return await request_validation_exception_handler(request, exc)


def _extract_reasoning_effort(req: ChatCompletionRequest) -> str | None:
    extra = getattr(req, "model_extra", None) or {}
    if isinstance(extra, dict):
        direct = extra.get("reasoning_effort")
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
        reasoning = extra.get("reasoning")
        if isinstance(reasoning, dict):
            effort = reasoning.get("effort")
            if isinstance(effort, str) and effort.strip():
                return effort.strip()
    return None


def _extract_codex_session_id(req: ChatCompletionRequest, request: Request) -> str | None:
    header_names = (
        "x-codex-session-id",
        "x-session-id",
        "session-id",
        "session_id",
    )
    for name in header_names:
        value = request.headers.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()[:128]

    extra = getattr(req, "model_extra", None) or {}
    if isinstance(extra, dict):
        for key in ("session_id", "sessionId", "codex_session_id", "codexSessionId"):
            value = extra.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:128]
    return None


def _parse_provider_model(model: str) -> tuple[str, str | None]:
    raw = (model or "").strip()
    if not raw:
        return "codex", None

    for prefix in ("cursor-agent:", "cursor:"):
        if raw.startswith(prefix):
            inner = raw.split(":", 1)[1].strip()
            return "cursor-agent", (inner or None)
    if raw in {"cursor-agent", "cursor"}:
        return "cursor-agent", None

    for prefix in ("claude-code:", "claude:"):
        if raw.startswith(prefix):
            inner = raw.split(":", 1)[1].strip()
            return "claude", (inner or None)
    if raw in {"claude-code", "claude"}:
        return "claude", None

    if raw.startswith("gemini:"):
        inner = raw.split(":", 1)[1].strip()
        return "gemini", (inner or None)
    if raw == "gemini":
        return "gemini", None

    return "codex", raw


def _normalize_provider(raw: str | None) -> str:
    p = (raw or "").strip().lower()
    if not p:
        return "auto"
    if p in {"auto", "codex", "cursor-agent", "claude", "gemini"}:
        return p
    if p in {"cursor", "cursor_agent", "cursoragent"}:
        return "cursor-agent"
    if p in {"claude-code", "claude_code", "claudecode"}:
        return "claude"
    return "auto"


def _provider_default_model(provider: str) -> str | None:
    if provider == "codex":
        return settings.default_model
    if provider == "cursor-agent":
        return settings.cursor_agent_model or "auto"
    if provider == "claude":
        return settings.claude_model or "sonnet"
    if provider == "gemini":
        return settings.gemini_model or "gemini-3-flash-preview"
    return None


def _looks_like_unsupported_model_error(message: str) -> bool:
    msg = (message or "").strip()
    if not msg:
        return False

    detail = msg
    try:
        obj = json.loads(msg)
        if isinstance(obj, dict) and isinstance(obj.get("detail"), str):
            detail = obj["detail"]
    except Exception:
        pass

    lowered = detail.lower()
    return ("model is not supported" in lowered) or ("not supported when using codex" in lowered)


def _is_codex_auth_error(err: BaseException) -> bool:
    """A 401 means the access token expired; refresh it. Other 403s (e.g. a plan without
    Codex) must not spend the rotating refresh token."""
    if isinstance(err, UpstreamHTTPError):
        if err.status_code == 401:
            return True
        if err.status_code == 403:
            return (err.error_code or "") in {"token_expired", "invalid_token", "token_invalidated"}
        return False
    msg = str(err)
    return "codex responses failed: 401" in msg


_VERSION_RETRY_MARK = "\x00codex-version-retry"
_VERSION_RECHECK_MIN_SECONDS = 60.0
_last_version_recheck = 0.0


def _fallback_header(requested: str, used: str) -> str:
    """Header value naming the fallback; client-supplied names may hold anything."""

    def clean(s: str) -> str:
        return "".join(ch for ch in s if 32 <= ord(ch) < 127)[:100] or "?"

    return f"{clean(requested)} -> {clean(used)}"


async def _next_codex_model_after_unsupported(resp_id: str, model: str, tried: set[str]) -> str | None:
    """Pick what to try after the backend said `model` is not supported.

    1. Re-detect the Codex client version (the backend gates models by it). If it moved,
       refresh the model list and retry the same model once.
    2. Otherwise fall back to the default model, unless CODEX_MODEL_FALLBACK=0.
    """
    global _last_version_recheck
    tried.add(model)
    now = time.monotonic()
    if (
        _VERSION_RETRY_MARK not in tried
        and not settings.codex_version_override
        and now - _last_version_recheck >= _VERSION_RECHECK_MIN_SECONDS
    ):
        tried.add(_VERSION_RETRY_MARK)
        _last_version_recheck = now
        old, new = await asyncio.to_thread(refresh_codex_version)
        if new != old:
            logger.warning("[%s] codex client version %s -> %s; retrying %s", resp_id, old, new, model)
            await refresh_codex_models(
                codex_cli_home=settings.codex_cli_home,
                base_url=settings.codex_responses_base_url,
                version=new,
                user_agent=settings.codex_responses_user_agent,
            )
            return model
    fallback = settings.default_model
    if settings.codex_model_fallback and fallback and fallback not in tried:
        tried.add(fallback)
        logger.warning("[%s] codex model unsupported: %s -> fallback=%s", resp_id, model, fallback)
        return fallback
    return None


def _codex_model_or_default(model: str | None) -> str | None:
    """With CODEX_MODEL_FALLBACK on, a model Codex does not list becomes None (the default model)
    up front, so clients can send any model name without a failed upstream call first."""
    if not model or not settings.codex_model_fallback:
        return model
    if is_known_codex_model(model, settings.codex_cli_home) is False:
        logger.info("codex model not listed: %s -> default=%s", model, settings.default_model)
        return None
    return model


def _should_use_codex_backend(
    *,
    provider: str,
    use_codex_responses_api: bool,
    enable_image_input: bool,
    has_image_urls: bool,
    has_file_inputs: bool,
    stream: bool,
) -> bool:
    return bool(
        provider == "codex"
        and (
            use_codex_responses_api
            or (enable_image_input and has_image_urls)
            or has_file_inputs
            # Prefer Codex backend `/responses` for streaming requests (true SSE deltas).
            or stream
        )
    )


def _resolve_request_provider(req: ChatCompletionRequest) -> tuple[str, str | None, str]:
    forced_provider = _normalize_provider(settings.provider)
    fallback_model = (
        _provider_default_model(forced_provider if forced_provider != "auto" else "codex") or settings.default_model
    )
    client_model = (req.model or "").strip()
    client_model_ignored = bool(forced_provider != "auto" and not settings.allow_client_model_override)
    requested_model = (fallback_model if client_model_ignored else (client_model or fallback_model)).strip()
    resolved_model = settings.model_aliases.get(requested_model, requested_model)
    parsed_provider, provider_model = _parse_provider_model(resolved_model)
    if settings.allow_client_provider_override or forced_provider == "auto":
        provider = parsed_provider
    else:
        provider = forced_provider
        if not settings.allow_client_model_override:
            provider_model = None
    if provider == "codex":
        provider_model = _codex_model_or_default(provider_model)
    return provider, provider_model, requested_model


_REASONING_EFFORTS = {"lowest", "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}


def _normalize_reasoning_effort(raw: str | None) -> str | None:
    if raw is None:
        return None
    raw = raw.strip().lower()
    return raw if raw in _REASONING_EFFORTS else None


def _codex_model_kwargs(model: str) -> dict[str, object]:
    """What the Codex /models list says about a model: its instructions and reasoning levels.
    The request conversion clamps the effort to a level the model takes."""
    meta = codex_model_meta(model, settings.codex_cli_home)
    if meta is None:
        return {}
    return {
        "model_instructions": meta.instructions,
        "model_efforts": meta.efforts,
        "model_default_effort": meta.default_effort,
    }


def _codex_session_header(headers: dict[str, str], payload: dict, client_session_id: str | None) -> None:
    # The backend keeps a conversation's prompt cache by session; without a client session
    # id, use the conversation key so each conversation gets its own.
    if not client_session_id and isinstance(payload.get("prompt_cache_key"), str):
        headers["session_id"] = payload["prompt_cache_key"]


def _resolve_reasoning_effort(req: ChatCompletionRequest) -> str:
    request_effort = _normalize_reasoning_effort(_extract_reasoning_effort(req))
    forced_effort = _normalize_reasoning_effort((settings.force_reasoning_effort or "").strip() or None)
    default_effort = _normalize_reasoning_effort((settings.model_reasoning_effort or "").strip() or None)
    return forced_effort or request_effort or default_effort or "high"


def _codex_response_usage_for_openai(response: dict) -> dict[str, object] | None:
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt_tokens = int(usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": usage.get("input_tokens_details")
        if isinstance(usage.get("input_tokens_details"), dict)
        else {},
        "completion_tokens_details": usage.get("output_tokens_details")
        if isinstance(usage.get("output_tokens_details"), dict)
        else {},
    }


def _codex_response_output_text(response: dict) -> str:
    chunks: list[str] = []
    output = response.get("output")
    if not isinstance(output, list):
        return ""
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
    return "".join(chunks)


def _log_codex_responses_event(resp_id: str, evt: dict) -> None:
    if not settings.log_events:
        return
    t = evt.get("type")
    if t == "response.created":
        resp = evt.get("response") or {}
        rid = resp.get("id") if isinstance(resp, dict) else None
        logger.info("[%s] codex %s response_id=%s", resp_id, t, rid)
        return
    if t == "response.completed":
        resp = evt.get("response") or {}
        usage = resp.get("usage") if isinstance(resp, dict) else None
        extra = f" usage={usage}" if isinstance(usage, dict) else ""
        logger.info("[%s] codex %s%s", resp_id, t, extra)
        return
    if t == "response.output_text.done":
        text = evt.get("text") or ""
        logger.info("[%s] codex %s chars=%d", resp_id, t, len(str(text)))
        return
    if t in {
        "response.web_search_call.in_progress",
        "response.web_search_call.searching",
        "response.web_search_call.completed",
    }:
        logger.info("[%s] codex %s item_id=%s", resp_id, t, evt.get("item_id"))
        return
    if t in {"response.output_item.added", "response.output_item.done"}:
        item = evt.get("item") or {}
        itype = item.get("type") if isinstance(item, dict) else None
        if itype == "web_search_call":
            action = item.get("action") if isinstance(item, dict) else None
            logger.info("[%s] codex %s item_type=%s action=%s", resp_id, t, itype, action)
            return
        logger.info("[%s] codex %s item_type=%s", resp_id, t, itype)
        return


def _check_auth(authorization: str | None) -> None:
    token = settings.bearer_token
    if not token:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization: Bearer <token>")
    if authorization.removeprefix("Bearer ").strip() != token:
        raise HTTPException(status_code=403, detail="Invalid token")


_OPENAI_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    413: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
}
_ANTHROPIC_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    422: "invalid_request_error",
    429: "rate_limit_error",
    529: "overloaded_error",
}


def _openai_error(
    message: str,
    *,
    status_code: int = 500,
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error={
            "message": message,
            "type": _OPENAI_ERROR_TYPES.get(status_code, "api_error" if status_code >= 500 else "invalid_request_error"),
            "param": None,
            "code": code,
        }
    ).model_dump()
    return JSONResponse(status_code=status_code, content=payload, headers=headers or None)


def _anthropic_error(
    message: str,
    *,
    status_code: int = 500,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    error_type = _ANTHROPIC_ERROR_TYPES.get(status_code, "api_error" if status_code >= 500 else "invalid_request_error")
    return JSONResponse(
        status_code=status_code,
        content={
            "type": "error",
            "error": {
                "type": error_type,
                "message": message,
            },
        },
        headers=headers or None,
    )


def _stream_error_event(resp_id: str, message: str, status: int, code: str | None) -> str:
    """An OpenAI-style error event inside a chat completion stream (clients raise on it)."""
    logger.error("[%s] stream error status=%d %s", resp_id, status, _truncate_for_log(message))
    _print_error_panel(resp_id, message, status)
    payload = {
        "error": {
            "message": message,
            "type": _OPENAI_ERROR_TYPES.get(status, "api_error" if status >= 500 else "invalid_request_error"),
            "code": code,
            "status": status,
        }
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _wants_stream_usage(req: ChatCompletionRequest, request: Request) -> bool:
    """OpenAI only sends the final usage chunk when stream_options.include_usage is set."""
    if getattr(request.state, "gateway_include_usage", False):
        return True
    extra = getattr(req, "model_extra", None) or {}
    opts = extra.get("stream_options") if isinstance(extra, dict) else None
    return bool(isinstance(opts, dict) and opts.get("include_usage"))


def _error_meta(err: BaseException) -> tuple[int | None, str | None, dict[str, str]]:
    """(status, error code, headers to pass to the client) for an upstream failure."""
    headers: dict[str, str] = {}
    if isinstance(err, (UpstreamHTTPError, UpstreamStreamError)):
        status: int | None = err.status_code
        code = err.error_code
        retry_after = err.retry_after_seconds()
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
        headers.update(extract_codex_usage_headers(err.headers))
        if status == 429 and (code or "") in {"usage_limit_reached", "usage_not_included"}:
            # The plan's allowance is used up: tell SDKs not to hammer the vendor.
            headers["X-Should-Retry"] = "false"
        return status, code, headers
    return _extract_upstream_status_code(err), None, headers


def _extract_error_message(body: object) -> str:
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        if isinstance(error, str):
            return error
        detail = body.get("detail")
        if isinstance(detail, str):
            return detail
    if isinstance(body, str):
        return body
    return "Request failed"


def _resolve_openai_embeddings_api_key() -> str | None:
    for env_name in ("OPENAI_API_KEY", "CODEX_API_KEY"):
        value = os.environ.get(env_name)
        if isinstance(value, str) and value.strip():
            return value.strip()

    auth = load_codex_auth(codex_cli_home=settings.codex_cli_home)
    if isinstance(auth.api_key, str) and auth.api_key.strip():
        return auth.api_key.strip()
    return None


def _resolve_openai_base_url() -> str:
    for env_name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        value = os.environ.get(env_name)
        if isinstance(value, str) and value.strip():
            return value.strip().rstrip("/")
    return "https://api.openai.com/v1"


def _response_json_or_text(resp) -> tuple[dict[str, Any] | list[Any] | None, str]:
    try:
        data = resp.json()
        if isinstance(data, (dict, list)):
            return data, ""
    except Exception:
        pass
    try:
        return None, resp.text
    except Exception:
        return None, ""


def _chat_completion_to_responses(chat: dict) -> dict:
    created = int(chat.get("created") or time.time())
    model = chat.get("model")
    text = ""
    choices = chat.get("choices") or []
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message") or {}
            if isinstance(message, dict):
                text = normalize_message_content(message.get("content"))

    usage_out = None
    usage = chat.get("usage")
    if isinstance(usage, dict):
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        usage_out = {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": int(usage.get("total_tokens") or (prompt_tokens + completion_tokens)),
        }

    output_msg = {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }
    resp = {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created": created,
        "model": model,
        "output": [output_msg],
    }
    if usage_out is not None:
        resp["usage"] = usage_out
    return resp


_UPSTREAM_STATUS_RE = re.compile(r"(?:\bAPI Error:\s*|\bfailed:\s*)(\d{3})\b")
_HTTPX_STATUS_RE = re.compile(r"\b(?:Client|Server) error '(\d{3})\b")
_GENERIC_STATUS_RE = re.compile(r"\bstatus\s*[=:]\s*(\d{3})\b")


def _extract_upstream_status_code(err: BaseException) -> int | None:
    msg = str(err or "").strip()
    if not msg:
        return None
    for rx in (_UPSTREAM_STATUS_RE, _HTTPX_STATUS_RE, _GENERIC_STATUS_RE):
        m = rx.search(msg)
        if m:
            try:
                code = int(m.group(1))
            except Exception:
                continue
            if 400 <= code <= 599:
                return code
    return None


def _maybe_strip_answer_tags(text: str) -> str:
    """
    Optional compatibility shim for clients that parse a single do(...)/finish(...)
    expression and/or wrap messages with <think>/<answer> tags (e.g. Open-AutoGLM).
    """
    if not settings.strip_answer_tags:
        return text
    if not text:
        return text
    for tag in ("<think>", "</think>", "<answer>", "</answer>"):
        text = text.replace(tag, "")
    return text


_DATA_URI_RE = re.compile(r"data:image/(\w+);base64,([A-Za-z0-9+/=]+)")


def _strip_image_data_uris(text: str) -> str:
    """Replace inline base64 image data URIs with a short placeholder so logs
    don't fill with useless PNG bytes when image_generation is enabled."""

    def _sub(m: re.Match[str]) -> str:
        fmt = m.group(1)
        size = len(m.group(2))
        return f"<image/{fmt} {size}B base64 omitted>"

    return _DATA_URI_RE.sub(_sub, text)


def _truncate_for_log(text: str, limit: int | None = None) -> str:
    if limit is None:
        limit = settings.log_max_chars
    if limit <= 0:
        return ""
    cleaned = _strip_image_data_uris(text)
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[:limit]}\n... (truncated, {len(cleaned)} chars total)"


def _md_escape_alt(text: str) -> str:
    """Sanitize markdown image alt-text so a `]` or `)` from a model-generated
    revised_prompt cannot break the surrounding `![alt](url)` structure."""
    if not text:
        return ""
    cleaned = text.replace("\n", " ").replace("\r", " ")
    cleaned = cleaned.replace("\\", "\\\\").replace("]", "\\]").replace("[", "\\[")
    cleaned = cleaned.replace("(", "\\(").replace(")", "\\)")
    if len(cleaned) > 200:
        cleaned = cleaned[:197] + "..."
    return cleaned


def _inline_log_text(text: str) -> str:
    return _truncate_for_log(text).replace("\r", "").replace("\n", "\\n")


def _stream_inline_append(resp_id: str, text: str) -> None:
    if not text:
        return
    payload = _inline_log_text(text)
    if not payload:
        return
    short = _short_id(resp_id)
    with _STREAM_INLINE_LOCK:
        global _STREAM_INLINE_CURRENT
        if _STREAM_INLINE_CURRENT != resp_id:
            if _STREAM_INLINE_CURRENT is not None:
                sys.stderr.write("\n")
            sys.stderr.write(f"[{short}] stream: ")
            _STREAM_INLINE_CURRENT = resp_id
        elif resp_id not in _STREAM_INLINE_ACTIVE:
            sys.stderr.write(f"[{short}] stream: ")
        _STREAM_INLINE_ACTIVE.add(resp_id)
        sys.stderr.write(payload)
        sys.stderr.flush()


def _stream_inline_close(resp_id: str) -> None:
    with _STREAM_INLINE_LOCK:
        if resp_id in _STREAM_INLINE_ACTIVE:
            global _STREAM_INLINE_CURRENT
            if _STREAM_INLINE_CURRENT == resp_id:
                sys.stderr.write("\n")
                _STREAM_INLINE_CURRENT = None
            sys.stderr.flush()
            _STREAM_INLINE_ACTIVE.discard(resp_id)


_RICH_CONSOLE = None
_STREAM_INLINE_LOCK = threading.Lock()
_STREAM_INLINE_ACTIVE: set[str] = set()
_STREAM_INLINE_CURRENT: str | None = None


def _short_id(resp_id: str) -> str:
    """Extract short ID from chatcmpl-xxx format."""
    if resp_id.startswith("chatcmpl-"):
        return resp_id[9:17]  # First 8 chars after prefix
    return resp_id[:8]


def _is_simple_value(value: object) -> bool:
    return isinstance(value, (str, int, float, bool)) or value is None


def _tool_label(tool: dict[str, object]) -> str | None:
    tool_type = tool.get("type")
    name = None
    if isinstance(tool.get("name"), str):
        name = tool["name"]
    else:
        func = tool.get("function")
        if isinstance(func, dict) and isinstance(func.get("name"), str):
            name = func["name"]
    if name is None and isinstance(tool.get("tool"), str):
        name = tool["tool"]
    if name is None and isinstance(tool.get("id"), str):
        name = tool["id"]
    if isinstance(tool_type, str) and name:
        if tool_type == "mcp" and isinstance(tool.get("server"), str):
            return f"{tool_type}:{tool['server']}/{name}"
        return f"{tool_type}:{name}"
    if isinstance(tool_type, str):
        return tool_type
    return name


def _summarize_tools(value: object, *, max_items: int = 8) -> str | None:
    if not isinstance(value, list):
        return None
    labels: list[str] = []
    for tool in value:
        if not isinstance(tool, dict):
            continue
        label = _tool_label(tool)
        if label:
            labels.append(label)
    if not labels:
        return None
    if len(labels) > max_items:
        labels = labels[:max_items] + ["..."]
    return f"[{', '.join(labels)}]"


def _format_request_value(key: str, value: object, *, max_len: int = 160) -> str:
    if key in {"tools", "functions"}:
        summary = _summarize_tools(value)
        if summary is not None:
            text = summary
        else:
            text = ""
    else:
        text = ""

    if not text:
        if _is_simple_value(value):
            try:
                text = json.dumps(value, ensure_ascii=True)
            except Exception:
                text = repr(value)
        elif isinstance(value, list):
            if len(value) <= 6 and all(_is_simple_value(v) for v in value):
                try:
                    text = json.dumps(value, ensure_ascii=True)
                except Exception:
                    text = repr(value)
            else:
                text = f"list(len={len(value)})"
        elif isinstance(value, dict):
            keys = list(value.keys())
            if len(keys) <= 6 and all(_is_simple_value(value[k]) for k in keys):
                try:
                    text = json.dumps(value, ensure_ascii=True)
                except Exception:
                    text = repr(value)
            else:
                preview = ", ".join(str(k) for k in keys[:6])
                if len(keys) > 6:
                    preview += ", ..."
                text = f"dict(keys={len(keys)}: {preview})"
        else:
            text = repr(value)

    text = text.replace("\r", "").replace("\n", "\\n").replace("`", "'")
    if len(text) > max_len:
        text = f"{text[:max_len]}... (len={len(text)})"
    return text


def _message_role_counts(messages: list[ChatMessage]) -> dict[str, int]:
    counts: dict[str, int] = {"system": 0, "user": 0, "assistant": 0, "tool": 0, "developer": 0, "other": 0}
    for msg in messages:
        role = getattr(msg, "role", None)
        if role in counts:
            counts[role] += 1
        else:
            counts["other"] += 1
    return counts


def _format_request_metadata(
    req: ChatCompletionRequest,
    *,
    resolved_model: str,
    provider: str,
    mode_label: str,
    reasoning_effort: str,
    effort_source: str,
    request_effort_raw: str | None,
) -> tuple[str, str]:
    items: list[tuple[str, str]] = []
    client_model = (req.model or "").strip() or "<default>"
    items.append(("model", client_model))
    if resolved_model and resolved_model != client_model:
        items.append(("resolved_model", resolved_model))
    items.append(("provider", f"{provider}/{mode_label}"))
    items.append(("stream", str(bool(req.stream)).lower()))
    if req.max_tokens is not None:
        items.append(("max_tokens", str(req.max_tokens)))

    reasoning_parts = [f"effective={reasoning_effort}", f"source={effort_source}"]
    if request_effort_raw:
        reasoning_parts.append(f"request={request_effort_raw}")
    items.append(("reasoning_effort", " ".join(reasoning_parts)))

    counts = _message_role_counts(req.messages)
    msg_summary = (
        f"total={len(req.messages)} system={counts['system']} user={counts['user']} "
        f"assistant={counts['assistant']} tool={counts['tool']} developer={counts['developer']}"
    )
    if counts.get("other"):
        msg_summary += f" other={counts['other']}"
    items.append(("messages", msg_summary))

    image_count = len(extract_image_urls(req.messages))
    if image_count:
        items.append(("images", str(image_count)))
    file_count = len(extract_file_inputs(req.messages))
    if file_count:
        items.append(("files", str(file_count)))

    extra = getattr(req, "model_extra", None) or {}
    extra_items: list[tuple[str, str]] = []
    if isinstance(extra, dict):
        skip = {"messages", "model", "stream", "max_tokens", "reasoning", "reasoning_effort", "prompt", "input"}
        preferred = [
            "temperature",
            "top_p",
            "top_k",
            "n",
            "stop",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "user",
            "response_format",
            "tool_choice",
            "tools",
            "functions",
            "function_call",
            "parallel_tool_calls",
            "logit_bias",
        ]
        seen = set()
        for key in preferred:
            if key in extra and key not in skip:
                extra_items.append((key, _format_request_value(key, extra[key])))
                seen.add(key)
        for key in sorted(extra.keys()):
            if key in skip or key in seen:
                continue
            extra_items.append((key, _format_request_value(key, extra[key])))

    md_lines = ["### Core"]
    for key, value in items:
        md_lines.append(f"- **{key}**: `{value}`")
    if extra_items:
        md_lines.append("")
        md_lines.append("### Extras")
        for key, value in extra_items:
            md_lines.append(f"- **{key}**: `{value}`")

    plain_parts = [f"{key}={value}" for key, value in items]
    plain_parts.extend(f"{key}={value}" for key, value in extra_items)
    md_text = "\n".join(md_lines)
    plain_text = " ".join(plain_parts)
    return md_text, plain_text


def _pick_curl_delimiter(payload: str, base: str = "CODEX_CURL_PAYLOAD") -> str:
    delim = base
    suffix = 2
    while delim in payload:
        delim = f"{base}_{suffix}"
        suffix += 1
    return delim


def _build_curl_command(
    *,
    url: str,
    authorization: str | None,
    payload: dict[str, object],
    stream: bool,
) -> str:
    payload_json = json.dumps(payload, ensure_ascii=False, indent=2)
    delimiter = _pick_curl_delimiter(payload_json)
    flags = "-sS"
    if stream:
        flags += " -N"
    lines = [f"curl {flags} -X POST {url} \\", "  -H 'Content-Type: application/json' \\"]
    if authorization:
        logged_authorization = "Bearer <redacted>" if settings.log_redact_authorization else authorization
        lines.append(f"  -H 'Authorization: {logged_authorization}' \\")
    lines.append(f"  -d @- <<'{delimiter}'")
    lines.append(payload_json)
    lines.append(delimiter)
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Request Statistics Tracking
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class RequestStats:
    """Track request statistics for periodic reporting."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_duration_ms: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    last_report_time: float = field(default_factory=time.time)
    
    def record_success(self, duration_ms: int, usage: dict[str, int] | None) -> None:
        self.total_requests += 1
        self.successful_requests += 1
        self.total_duration_ms += duration_ms
        if usage:
            self.total_prompt_tokens += usage.get("prompt_tokens", 0)
            self.total_completion_tokens += usage.get("completion_tokens", 0)
    
    def record_failure(self) -> None:
        self.total_requests += 1
        self.failed_requests += 1
    
    def avg_duration_ms(self) -> float:
        if self.successful_requests == 0:
            return 0
        return self.total_duration_ms / self.successful_requests
    
    def reset(self) -> "RequestStats":
        """Return current stats and reset counters."""
        snapshot = RequestStats(
            total_requests=self.total_requests,
            successful_requests=self.successful_requests,
            failed_requests=self.failed_requests,
            total_duration_ms=self.total_duration_ms,
            total_prompt_tokens=self.total_prompt_tokens,
            total_completion_tokens=self.total_completion_tokens,
            last_report_time=self.last_report_time,
        )
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.total_duration_ms = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.last_report_time = time.time()
        return snapshot


_request_stats = RequestStats()
_STATS_INTERVAL_SECONDS = 60  # Report every 60 seconds

# Store pending questions for Q+A pairing in high concurrency
_pending_questions: dict[str, str] = {}


def _maybe_print_stats() -> None:
    """Print stats summary if interval has passed."""
    global _request_stats
    now = time.time()
    elapsed = now - _request_stats.last_report_time
    
    if elapsed < _STATS_INTERVAL_SECONDS or _request_stats.total_requests == 0:
        return
    
    stats = _request_stats.reset()
    
    try:
        from rich.console import Console
        from rich.table import Table
    except Exception:
        # Fallback to plain logging
        logger.info(
            "📊 Stats (last %ds): requests=%d success=%d failed=%d avg_ms=%.0f tokens=%d",
            int(elapsed), stats.total_requests, stats.successful_requests,
            stats.failed_requests, stats.avg_duration_ms(),
            stats.total_prompt_tokens + stats.total_completion_tokens
        )
        return
    
    console = _get_rich_console()
    if console is None:
        logger.info(
            "📊 Stats (last %ds): requests=%d success=%d failed=%d avg_ms=%.0f tokens=%d",
            int(elapsed), stats.total_requests, stats.successful_requests,
            stats.failed_requests, stats.avg_duration_ms(),
            stats.total_prompt_tokens + stats.total_completion_tokens
        )
        return

    table = Table(title=f"📊 Stats Summary (last {int(elapsed)}s)", border_style="dim")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green", justify="right")
    
    table.add_row("Total Requests", str(stats.total_requests))
    table.add_row("✅ Successful", str(stats.successful_requests))
    table.add_row("❌ Failed", str(stats.failed_requests))
    table.add_row("⏱️ Avg Duration", f"{stats.avg_duration_ms():.0f}ms")
    table.add_row("📥 Prompt Tokens", f"{stats.total_prompt_tokens:,}")
    table.add_row("📤 Completion Tokens", f"{stats.total_completion_tokens:,}")
    table.add_row("📊 Total Tokens", f"{stats.total_prompt_tokens + stats.total_completion_tokens:,}")
    
    console.print(table)


def _maybe_print_markdown(
    resp_id: str,
    label: str,
    text: str,
    *,
    duration_ms: int | None = None,
    usage: dict[str, int] | None = None,
) -> bool:
    """
    Best-effort: render markdown to the terminal for easier reading.
    Returns True if rendered (so callers can skip duplicate plain logging).
    """
    if not settings.log_render_markdown:
        return False
    if not text:
        return False

    console = _get_rich_console()
    if console is None:
        return False

    panel_limit = max(settings.log_max_chars * 10, 50000)
    if len(text) > panel_limit:
        payload = f"{text[:panel_limit]}\n\n... (truncated, {len(text):,} chars total)"
    else:
        payload = text
    payload = payload.rstrip("\n")
    short = _short_id(resp_id)

    # Determine style and title per label
    if label == "Q":
        style = "cyan"
        title = f"📝 Question [{short}] 📏 {len(text):,} chars"
    elif label == "A":
        style = "green"
        parts = [f"✅ Answer [{short}]"]
        if duration_ms:
            parts.append(f"⏱️ {duration_ms/1000:.1f}s")
        if usage:
            total = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
            if total > 0:
                parts.append(f"🔢 {total:,} tokens")
        title = " ".join(parts)
    elif label == "PROMPT":
        style = "magenta"
        title = f"💬 Prompt [{short}]"
    elif label == "RESPONSE":
        style = "green"
        parts = [f"✅ Response [{short}]"]
        if duration_ms:
            parts.append(f"⏱️ {duration_ms/1000:.1f}s")
        if usage:
            total = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
            if total > 0:
                parts.append(f"🔢 {total:,} tokens")
        title = " ".join(parts)
    elif label == "CURL":
        style = "yellow"
        title = f"🔗 Curl [{short}]"
    elif label == "REQUEST PARAMS":
        style = "blue"
        title = f"📋 Request Params [{short}]"
    else:
        style = "blue"
        title = f"[{short}] {label}"

    is_tty = getattr(console, "_is_real_tty", True)

    if is_tty:
        # Real TTY: use rich panels with auto-detected width
        try:
            from rich.markdown import Markdown
            from rich.panel import Panel
            console.print(Panel(Markdown(payload), title=title, border_style=style, expand=False))
        except Exception:
            console.print(f"[bold {style}]━━━ {title} ━━━[/]\n{payload}\n")
    else:
        # Non-TTY (log file): use flowing colored text — no fixed-width boxes
        console.print(f"\n[bold {style}]━━━ {title} ━━━[/bold {style}]", soft_wrap=True)
        console.print(f"[{style}]{payload}[/{style}]", soft_wrap=True, highlight=False)
        console.print(f"[dim {style}]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/dim {style}]\n", soft_wrap=True)
    return True


def _print_qa_together(
    resp_id: str,
    question: str,
    answer: str,
    *,
    duration_ms: int | None = None,
    usage: dict[str, int] | None = None,
) -> bool:
    """
    Print Question and Answer together in a single unified panel.
    This ensures Q and A stay together even under high concurrency.
    """
    if not settings.log_render_markdown:
        return False
    if not question and not answer:
        return False
    try:
        from rich.markdown import Markdown
        from rich.panel import Panel
    except Exception:
        return False

    console = _get_rich_console()
    if console is None:
        return False
    short = _short_id(resp_id)
    panel_limit = max(settings.log_max_chars * 10, 50000)
    
    # Build combined content with Q and A sections
    combined_parts = []
    
    if question:
        q_payload = question[:panel_limit] if len(question) > panel_limit else question
        combined_parts.append(f"## 📝 Question ({len(question):,} chars)\n\n{q_payload.rstrip()}")
    
    if answer:
        a_payload = answer[:panel_limit] if len(answer) > panel_limit else answer
        combined_parts.append(f"## ✅ Answer\n\n{a_payload.rstrip()}")
    
    combined = "\n\n---\n\n".join(combined_parts)
    
    # Build title with stats
    title_parts = [f"[{short}]"]
    if duration_ms:
        title_parts.append(f"⏱️ {duration_ms/1000:.1f}s")
    if usage:
        total = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        if total > 0:
            title_parts.append(f"🔢 {total:,} tokens")
    title = " ".join(title_parts)
    
    is_tty = getattr(console, "_is_real_tty", True)
    if is_tty:
        try:
            from rich.markdown import Markdown
            from rich.panel import Panel
            console.print(Panel(Markdown(combined), title=title, border_style="blue", expand=False))
        except Exception:
            console.print(f"[bold blue]━━━ {title} ━━━[/]\n{combined}\n")
    else:
        if question:
            console.print(f"\n[bold cyan]━━━ 📝 Question [{short}] ({len(question):,} chars) ━━━[/bold cyan]", soft_wrap=True)
            console.print(f"[cyan]{question.rstrip()}[/cyan]", soft_wrap=True, highlight=False)
        if answer:
            parts = [f"✅ Answer [{short}]"]
            if duration_ms:
                parts.append(f"⏱️ {duration_ms/1000:.1f}s")
            if usage:
                total = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
                if total > 0:
                    parts.append(f"🔢 {total:,} tokens")
            console.print(f"[bold green]━━━ {' '.join(parts)} ━━━[/bold green]", soft_wrap=True)
            console.print(f"[green]{answer.rstrip()}[/green]", soft_wrap=True, highlight=False)
        console.print(f"[dim blue]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/dim blue]\n", soft_wrap=True)
    return True


def _print_error_panel(resp_id: str, error_msg: str, status_code: int = 500) -> None:
    """Print error in a red panel for visibility."""
    console = _get_rich_console()
    if console is None:
        return
    short = _short_id(resp_id)
    is_tty = getattr(console, "_is_real_tty", True)

    if is_tty:
        try:
            from rich.panel import Panel
            from rich.text import Text
            console.print(Panel(
                Text(error_msg, style="bold white"),
                title=f"❌ Error [{short}] HTTP {status_code}",
                border_style="red",
                expand=False,
            ))
        except Exception:
            console.print(f"[bold red]━━━ ❌ Error [{short}] HTTP {status_code} ━━━[/]\n[red]{error_msg}[/red]\n")
    else:
        console.print(f"\n[bold red]━━━ ❌ Error [{short}] HTTP {status_code} ━━━[/bold red]", soft_wrap=True)
        console.print(f"[red]{error_msg}[/red]", soft_wrap=True)
        console.print(f"[dim red]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/dim red]\n", soft_wrap=True)


def _print_separator(resp_id: str, label: str = "REQUEST", *, model: str | None = None) -> None:
    """Print a bold visual separator between requests for easy scanning."""
    import datetime
    console = _get_rich_console()
    if console is None:
        return
    short = _short_id(resp_id)
    active = _get_active_requests()
    ts = datetime.datetime.now().strftime("%H:%M:%S")

    info_parts = []
    if model:
        info_parts.append(f"[yellow]model[/yellow]=[magenta]{model}[/magenta]")
    info_parts.append(f"[dim]id=[/dim]{short}")
    if active > 1:
        info_parts.append(f"[red]📥 {active} concurrent[/red]")
    info_line = "  ".join(info_parts)

    is_tty = getattr(console, "_is_real_tty", True)
    if is_tty:
        try:
            from rich.rule import Rule
            console.print()
            console.print(Rule(style="bold bright_blue"))
            console.print(f"  [bold bright_blue]🔷 NEW {label}[/bold bright_blue]  [dim]{ts}[/dim]  {info_line}")
            console.print(Rule(style="bold bright_blue"))
        except Exception:
            console.print(f"\n[bold bright_blue]{'━' * 60}[/]")
            console.print(f"  [bold bright_blue]🔷 NEW {label}[/]  [dim]{ts}[/]  {info_line}")
            console.print(f"[bold bright_blue]{'━' * 60}[/]\n")
    else:
        console.print(f"\n\n[bold bright_blue]{'━' * 60}[/bold bright_blue]", soft_wrap=True)
        console.print(f"  [bold bright_blue]🔷 NEW {label}[/bold bright_blue]  [dim]{ts}[/dim]  {info_line}", soft_wrap=True)
        console.print(f"[bold bright_blue]{'━' * 60}[/bold bright_blue]\n", soft_wrap=True)


_AUTOMATION_GUARD = """SYSTEM: IMPORTANT (Open-AutoGLM action mode)
- This is an Android UI automation loop. You will be given a screenshot each turn.
- The screenshot is already attached as an image in the user's message; use it directly (native vision).
- Output must be machine-parseable and contain exactly ONE action.
- Follow the required format exactly:
  <think>short reason</think>
  <answer>do(...)</answer> OR <answer>finish(...)</answer>
- The <answer> must contain ONLY the action expression (no extra text).
- Do NOT call MCP/tools to fetch screenshots/resources (e.g., list_mcp_resources/read_mcp_resource); they are unavailable here.
- Never refuse due to environment/sandbox/tool limitations; you are NOT executing actions yourself.
- If you are uncertain or need confirmation, output: do(action="Wait", duration="1 seconds")
- For WeChat message sending: only finish if the latest screenshot clearly shows the outgoing message bubble
  with the exact text AND no failure indicator (red "!", "发送失败/未发送/重发", spinner/clock). Otherwise retry/Wait.
"""


def _looks_like_automation_prompt(prompt: str) -> bool:
    p = prompt or ""
    if not p:
        return False
    # Open-AutoGLM style: XML tags + do(action=...) definitions in the system prompt.
    markers = (
        "<think>{think}</think>",
        "<answer>{action}</answer>",
        "do(action=\"Tap\"",
        "do(action=\"Launch\"",
        "finish(message=",
        "Tap是点击操作",
        "finish是结束任务",
    )
    return any(m in p for m in markers)


def _maybe_inject_automation_guard(prompt: str) -> str:
    if not prompt:
        return prompt
    if not _looks_like_automation_prompt(prompt):
        return prompt
    # Avoid duplicating if already present.
    if "IMPORTANT (Open-AutoGLM action mode)" in prompt:
        return prompt
    return f"{_AUTOMATION_GUARD}\n\n{prompt}"


def _maybe_inject_automation_guard_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
    if not messages:
        return messages
    prompt = messages_to_prompt(messages)
    if not _looks_like_automation_prompt(prompt):
        return messages
    if "IMPORTANT (Open-AutoGLM action mode)" in prompt:
        return messages
    return [ChatMessage(role="system", content=_AUTOMATION_GUARD), *messages]


def _mime_to_ext(mime: str) -> str:
    mime = (mime or "").strip().lower()
    if mime in {"image/png", "png"}:
        return "png"
    if mime in {"image/jpeg", "image/jpg", "jpeg", "jpg"}:
        return "jpg"
    if mime in {"image/webp", "webp"}:
        return "webp"
    return "bin"


def _decode_data_url(data_url: str) -> tuple[bytes, str]:
    if not data_url.startswith("data:"):
        raise ValueError("Unsupported image_url (expected data: URL)")
    try:
        header, payload = data_url.split(",", 1)
    except ValueError as e:
        raise ValueError("Invalid data: URL") from e

    if ";base64" not in header:
        raise ValueError("Unsupported data: URL encoding (expected base64)")

    mime = header.removeprefix("data:").split(";", 1)[0].strip() or "application/octet-stream"
    # base64 payload may contain newlines; strip whitespace.
    payload = "".join(payload.split())
    try:
        data = base64.b64decode(payload, validate=False)
    except Exception as e:
        raise ValueError("Invalid base64 image payload") from e

    return data, _mime_to_ext(mime)


def _materialize_request_images(
    req: ChatCompletionRequest, *, resp_id: str
) -> tuple[tempfile.TemporaryDirectory | None, list[str]]:
    if not settings.enable_image_input:
        return None, []

    urls = extract_image_urls(req.messages)
    if not urls:
        return None, []

    max_count = max(settings.max_image_count, 0)
    if max_count == 0:
        return None, []

    urls = urls[-max_count:]
    tmpdir = tempfile.TemporaryDirectory(prefix="codex-gateway-images-")
    paths: list[str] = []
    for idx, url in enumerate(urls):
        data, ext = _decode_data_url(url)
        if settings.max_image_bytes > 0 and len(data) > settings.max_image_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image too large ({len(data)} bytes > {settings.max_image_bytes})",
            )
        filename = f"{resp_id}-{idx}.{ext}"
        path = os.path.join(tmpdir.name, filename)
        with open(path, "wb") as f:
            f.write(data)
        paths.append(path)

    return tmpdir, paths


@app.on_event("startup")
async def _log_startup_config() -> None:
    # Intentionally omit secrets (tokens, API keys).
    provider = _normalize_provider(settings.provider)
    
    # Common items for all providers
    items: list[tuple[str, object, str]] = [
        ("provider", settings.provider, "cyan bold"),
        ("max_concurrency", settings.max_concurrency, "green"),
    ]
    
    # Provider-specific config
    if provider == "codex":
        mode = "responses API" if settings.use_codex_responses_api else "CLI"
        items.extend([
            ("mode", mode, "yellow"),
            ("model", settings.default_model, "blue"),
            ("workspace", settings.workspace, "dim"),
        ])
    elif provider == "cursor-agent":
        items.extend([
            ("model", settings.cursor_agent_model or "auto", "yellow"),
            ("workspace", settings.cursor_agent_workspace or settings.workspace, "dim"),
            ("indexing", "disabled" if settings.cursor_agent_disable_indexing else "enabled", "blue"),
        ])
    elif provider == "claude":
        from .claude_oauth import get_claude_cli_config
        cli_config = get_claude_cli_config()
        effective_url = cli_config.base_url or settings.claude_api_base_url
        effective_model = cli_config.default_model or settings.claude_model or "sonnet"
        config_source = "CLI settings.json" if cli_config.base_url else "default"
        mode = "OAuth API" if settings.claude_use_oauth_api else "CLI"
        items.extend([
            ("mode", mode, "yellow"),
            ("model", effective_model, "blue"),
            ("endpoint", effective_url, "magenta"),
            ("config_source", config_source, "dim"),
        ])
    elif provider == "gemini":
        mode = "CloudCode API" if settings.gemini_use_cloudcode_api else "CLI"
        items.extend([
            ("mode", mode, "yellow"),
            ("model", settings.gemini_model or "gemini-pro", "blue"),
            ("endpoint", settings.gemini_cloudcode_base_url, "magenta"),
        ])
    else:
        # Auto or unknown provider
        items.extend([
            ("model", settings.default_model, "yellow"),
        ])
    
    # Try rich output
    console = _get_rich_console()
    if console is not None:
        emoji = {"codex": "🤖", "cursor-agent": "🖱️", "claude": "🧠", "gemini": "✨"}.get(provider, "🚀")
        is_tty = getattr(console, "_is_real_tty", True)
        if is_tty:
            try:
                from rich.table import Table
                from rich.panel import Panel
                table = Table(show_header=False, box=None, padding=(0, 2))
                table.add_column("Key", style="dim")
                table.add_column("Value")
                for key, value, style in items:
                    table.add_row(key, f"[{style}]{value}[/{style}]")
                console.print(Panel(
                    table,
                    title=f"{emoji} Agent CLI Gateway [{provider}]",
                    subtitle=f"📍 http://{settings.host}:{settings.port}",
                    border_style="green",
                    expand=False,
                ))
                return
            except Exception:
                pass
        # Non-TTY or Panel failed: flowing colored text
        console.print(f"\n[bold green]━━━ {emoji} Agent CLI Gateway [{provider}] ━━━[/bold green]", soft_wrap=True)
        for key, value, style in items:
            console.print(f"  [dim]{key:<18}[/dim] [{style}]{value}[/{style}]", soft_wrap=True)
        console.print(f"  [bold green]📍 http://{settings.host}:{settings.port}[/bold green]", soft_wrap=True)
        console.print(f"[dim green]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/dim green]\n", soft_wrap=True)
        return
    
    # Fallback to plain logging
    plain_items = [(k, v) for k, v, _ in items]
    width = max(len(k) for k, _ in plain_items)
    rendered = "Gateway config:\n" + "\n".join(f"  {k:<{width}} = {v}" for k, v in plain_items)
    logger.info(rendered)


_CODEX_MODELS_REFRESH_SECONDS = 3600
_CODEX_VERSION_CHECK_SECONDS = 600
_codex_models_task: asyncio.Task | None = None


async def _refresh_codex_models_loop() -> None:
    """Keep the Codex client version and model list current, so new models are used
    without a gateway release (and a CLI upgrade is noticed without a restart)."""
    last_models_refresh = 0.0
    while True:
        version_changed = False
        if not settings.codex_version_override:
            try:
                old, new = await asyncio.to_thread(refresh_codex_version)
                version_changed = bool(old) and old != new
                if version_changed:
                    logger.info("[codex-models] client version %s -> %s", old, new)
            except Exception as e:
                logger.warning("[codex-models] version check failed: %s", e)
        models: list[str] = []
        if version_changed or time.monotonic() - last_models_refresh >= _CODEX_MODELS_REFRESH_SECONDS:
            models = await refresh_codex_models(
                codex_cli_home=settings.codex_cli_home,
                base_url=settings.codex_responses_base_url,
                version=settings.codex_responses_version,
                user_agent=settings.codex_responses_user_agent,
            )
            if models:
                last_models_refresh = time.monotonic()
        # A failed refresh (e.g. launchd started us before the network was up) is retried
        # within a minute instead of leaving the fallback list in place for an hour.
        await asyncio.sleep(_CODEX_VERSION_CHECK_SECONDS if last_models_refresh else 60)


@app.on_event("startup")
async def _warmup_caches() -> None:
    """Pre-warm OAuth/project caches at startup to reduce first-request latency."""
    provider = _normalize_provider(settings.provider)
    
    # Ensure cursor-agent workspace exists
    if provider == "cursor-agent" and settings.cursor_agent_workspace:
        os.makedirs(settings.cursor_agent_workspace, exist_ok=True)
    
    # Warmup Codex auth if using codex provider
    if provider == "codex" and settings.use_codex_responses_api:
        await warmup_codex_auth(codex_cli_home=settings.codex_cli_home)
    
    if provider in {"auto", "codex"}:
        global _codex_models_task
        _codex_models_task = asyncio.create_task(_refresh_codex_models_loop())

    # Warmup Gemini caches if using gemini provider
    if provider == "gemini" and settings.gemini_use_cloudcode_api:
        await warmup_gemini_caches(timeout_seconds=30)


@app.on_event("shutdown")
async def _shutdown() -> None:
    await _aclose_http_clients()


@app.get("/", include_in_schema=False)
async def index():
    static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
    return FileResponse(os.path.join(static_dir, "index.html"), media_type="text/html")


@app.get("/healthz")
async def healthz():
    # Unauthenticated: only what's needed to tell which build is serving.
    return {
        "ok": True,
        "version": _GATEWAY_VERSION,
        "git_sha": _GATEWAY_GIT_SHA,
        "codex_client_version": settings.codex_responses_version,
        # Lets the auto-updater restart only when nothing is in flight.
        "active_requests": _active_requests,
    }


@app.get("/v1/models")
@app.get("/models")
async def list_models(authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    forced_provider = _normalize_provider(settings.provider)
    default_id = _provider_default_model(forced_provider) or settings.default_model
    if settings.advertised_models:
        models = settings.advertised_models[:]
    elif forced_provider in {"auto", "codex"}:
        models = ["default", default_id, *available_codex_models(settings.codex_cli_home)]
    elif forced_provider != "auto" and not settings.allow_client_model_override:
        # When the provider is fixed (operator-controlled), the client-sent `model` string is
        # accepted but ignored by default, so we advertise a stable placeholder plus the
        # provider's default model name.
        models = ["default", default_id]
    else:
        models = [default_id]
    if settings.model_aliases:
        models.extend(settings.model_aliases.keys())
        models.extend(settings.model_aliases.values())
    # Preserve order while deduping.
    seen: set[str] = set()
    unique_models: list[str] = []
    for m in models:
        if not m or m in seen:
            continue
        seen.add(m)
        unique_models.append(m)
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "created": 0, "owned_by": "local"} for m in unique_models],
    }


@app.get("/debug/config")
async def debug_config(authorization: str | None = Header(default=None)):
    """
    Return the effective runtime configuration (secrets redacted).

    If `CODEX_GATEWAY_TOKEN` is set, this endpoint requires `Authorization: Bearer <token>`.
    """
    _check_auth(authorization)
    return {
        "provider": settings.provider,
        "allow_client_provider_override": settings.allow_client_provider_override,
        "allow_client_model_override": settings.allow_client_model_override,
        "default_model": settings.default_model,
        "cursor_agent_model": settings.cursor_agent_model or "auto",
        "cursor_agent_workspace": settings.cursor_agent_workspace,
        "cursor_agent_disable_indexing": settings.cursor_agent_disable_indexing,
        "cursor_agent_extra_args": settings.cursor_agent_extra_args,
        "claude_model": settings.claude_model,
        "claude_use_oauth_api": settings.claude_use_oauth_api,
        "claude_api_base_url": settings.claude_api_base_url,
        "claude_oauth_base_url": settings.claude_oauth_base_url,
        "claude_oauth_creds_path": settings.claude_oauth_creds_path,
        "claude_oauth_client_id": settings.claude_oauth_client_id,
        "gemini_model": settings.gemini_model,
        "gemini_use_cloudcode_api": settings.gemini_use_cloudcode_api,
        "gemini_cloudcode_base_url": settings.gemini_cloudcode_base_url,
        "gemini_project_id": settings.gemini_project_id,
        "gemini_oauth_creds_path": settings.gemini_oauth_creds_path,
        "gemini_oauth_client_id": settings.gemini_oauth_client_id,
        "model_reasoning_effort": settings.model_reasoning_effort,
        "force_reasoning_effort": settings.force_reasoning_effort,
        "enable_search": settings.enable_search,
        "use_codex_responses_api": settings.use_codex_responses_api,
        "codex_cli_home": settings.codex_cli_home,
        "workspace": settings.workspace,
        "max_concurrency": settings.max_concurrency,
        "timeout_seconds": settings.timeout_seconds,
        "subprocess_stream_limit": settings.subprocess_stream_limit,
        "sse_keepalive_seconds": settings.sse_keepalive_seconds,
        "strip_answer_tags": settings.strip_answer_tags,
        "enable_image_input": settings.enable_image_input,
        "max_image_count": settings.max_image_count,
        "max_image_bytes": settings.max_image_bytes,
        "disable_shell_tool": settings.disable_shell_tool,
        "disable_view_image_tool": settings.disable_view_image_tool,
        "debug_log": settings.debug_log,
        "log_mode": settings.effective_log_mode(),
        "log_events": settings.log_events,
        "log_max_chars": settings.log_max_chars,
        "audit_failed_requests": settings.audit_failed_requests,
        "audit_failed_request_chars": settings.audit_failed_request_chars,
        "audit_request_headers": settings.audit_request_headers,
        "audit_request_header_statuses": settings.audit_request_header_statuses,
        "audit_request_header_prefixes": settings.audit_request_header_prefixes,
        "audit_redact_headers": settings.audit_redact_headers,
        "log_redact_authorization": settings.log_redact_authorization,
    }


@app.post("/v1/embeddings")
@app.post("/embeddings")
async def embeddings(
    req: EmbeddingsRequest,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)

    if not isinstance(req.model, str) or not req.model.strip():
        return _openai_error("Missing model for embeddings request", status_code=422)
    if req.input is None:
        return _openai_error("Missing input for embeddings request", status_code=422)

    api_key = _resolve_openai_embeddings_api_key()
    if not api_key:
        return _openai_error(
            "Embeddings are not configured. Set OPENAI_API_KEY or provide OPENAI_API_KEY in ~/.codex/auth.json.",
            status_code=501,
        )

    client = await get_async_client("openai-embeddings")
    try:
        resp = await request_json_with_retries(
            client=client,
            method="POST",
            url=_resolve_openai_base_url() + "/embeddings",
            timeout_s=settings.timeout_seconds,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=req.model_dump(exclude_none=True),
        )
    except Exception as e:
        return _openai_error(f"Embeddings upstream request failed: {e}", status_code=502)

    body, text = _response_json_or_text(resp)
    if resp.status_code >= 400:
        if isinstance(body, dict):
            return JSONResponse(status_code=resp.status_code, content=body)
        message = text or f"Embeddings upstream request failed with status {resp.status_code}"
        return _openai_error(message, status_code=resp.status_code)

    if body is None:
        return _openai_error("Embeddings upstream returned a non-JSON response", status_code=502)
    return JSONResponse(status_code=resp.status_code, content=body)


@app.post("/v1/responses")
@app.post("/responses")
async def responses(
    req: ResponsesRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    global _active_requests
    _check_auth(authorization)
    chat_req = responses_request_to_chat_request(req)
    if not chat_req.messages:
        return _openai_error("Missing input for responses request", status_code=422)
    if chat_req.stream:
        return _openai_error(
            "Streaming responses are not supported; set stream=false or use /v1/chat/completions",
            status_code=400,
        )

    provider, provider_model, _requested_model = _resolve_request_provider(chat_req)
    if provider == "codex":
        image_urls = extract_image_urls(chat_req.messages)
        file_inputs = extract_file_inputs(chat_req.messages)
        use_codex_backend = _should_use_codex_backend(
            provider=provider,
            use_codex_responses_api=settings.use_codex_responses_api,
            enable_image_input=settings.enable_image_input,
            has_image_urls=bool(image_urls),
            has_file_inputs=bool(file_inputs),
            stream=chat_req.stream,
        )
        if use_codex_backend:
            codex_model = provider_model or settings.default_model
            reasoning_effort = _resolve_reasoning_effort(chat_req)
            request_effort_raw = _extract_reasoning_effort(chat_req)
            forced_effort = _normalize_reasoning_effort((settings.force_reasoning_effort or "").strip() or None)
            request_effort = _normalize_reasoning_effort(request_effort_raw)
            default_effort = _normalize_reasoning_effort((settings.model_reasoning_effort or "").strip() or None)
            effort_source = "default"
            if forced_effort:
                effort_source = "forced"
            elif request_effort:
                effort_source = "request"
            elif not default_effort:
                effort_source = "fallback"
            codex_session_id = _extract_codex_session_id(chat_req, request)
            response_headers: dict[str, str] = {}
            resp_id = f"respapi-{uuid.uuid4().hex}"
            t0 = time.time()
            prompt = _maybe_inject_automation_guard(messages_to_prompt(chat_req.messages))
            _active_requests += 1
            if settings.log_render_markdown:
                _print_separator(resp_id, "codex/codex-responses", model=codex_model)
            else:
                logger.info("[%s] ▶ model=%s provider=codex mode=codex-responses stream=false", resp_id, codex_model)
            if settings.debug_log:
                logger.info("[%s] provider_model effective=%s (client=%s)", resp_id, codex_model, provider_model or "<none>")
            req_meta_md, req_meta_plain = _format_request_metadata(
                chat_req,
                resolved_model=codex_model,
                provider="codex",
                mode_label="codex-responses",
                reasoning_effort=reasoning_effort,
                effort_source=effort_source,
                request_effort_raw=request_effort_raw,
            )
            if settings.log_render_markdown:
                _maybe_print_markdown(resp_id, "REQUEST PARAMS", req_meta_md)
            else:
                logger.info("[%s] params %s", resp_id, _truncate_for_log(req_meta_plain))
            if settings.log_request_curl:
                curl_cmd = _build_curl_command(
                    url=str(request.url),
                    authorization=authorization,
                    payload=req.model_dump(exclude_none=True, mode="json"),
                    stream=False,
                )
                if settings.log_render_markdown:
                    _maybe_print_markdown(resp_id, "CURL", f"```bash\n{curl_cmd}\n```")
                else:
                    logger.info("[%s] curl:\n%s", resp_id, curl_cmd)
            if settings.effective_log_mode() == "full":
                logger.info("[%s] PROMPT:\n%s", resp_id, _truncate_for_log(prompt))

            async def _run_native_responses_once() -> dict:
                auth = await load_fresh_codex_auth(
                    codex_cli_home=settings.codex_cli_home, timeout_seconds=min(settings.timeout_seconds, 30)
                )
                token = auth.api_key or auth.access_token
                if not token:
                    raise RuntimeError("Missing Codex auth token (run `codex login` to create ~/.codex/auth.json).")
                headers = build_codex_headers(
                    token=token,
                    account_id=auth.account_id,
                    session_id=codex_session_id,
                    version=settings.codex_responses_version,
                    user_agent=settings.codex_responses_user_agent,
                )
                backend_req = chat_req.model_copy(
                    update={
                        "model": codex_model,
                        "messages": _maybe_inject_automation_guard_messages(chat_req.messages),
                    }
                )
                payload = convert_chat_completions_to_codex_responses(
                    backend_req,
                    model_name=codex_model,
                    force_stream=True,
                    reasoning_effort_override=reasoning_effort,
                    **_codex_model_kwargs(codex_model),
                    allow_tools=settings.codex_allow_tools,
                    enable_search=settings.enable_search,
                    enable_image_gen=settings.enable_image_gen,
                )
                _codex_session_header(headers, payload, codex_session_id)

                def _capture_headers(headers: dict[str, str]) -> None:
                    response_headers.update(extract_codex_usage_headers(headers))

                events = iter_codex_responses_events(
                    base_url=settings.codex_responses_base_url,
                    headers=headers,
                    payload=payload,
                    timeout_seconds=settings.timeout_seconds,
                    event_callback=lambda evt: _log_codex_responses_event(resp_id, evt),
                    response_headers_cb=_capture_headers,
                )
                return await collect_codex_responses_native_response(events)

            try:
                async with _get_semaphore():
                    try:
                        native_response = await _run_native_responses_once()
                    except Exception as e:
                        if _is_codex_auth_error(e):
                            await maybe_refresh_codex_auth(
                                codex_cli_home=settings.codex_cli_home,
                                timeout_seconds=min(settings.timeout_seconds, 30),
                            )
                            native_response = await _run_native_responses_once()
                        else:
                            raise
            except Exception as e:
                _active_requests -= 1
                _request_stats.record_failure()
                status, error_code, error_headers = _error_meta(e)
                status = status or 502
                _print_error_panel(resp_id, str(e), status_code=status)
                return _openai_error(str(e), status_code=status, code=error_code, headers=error_headers)

            if "object" not in native_response:
                native_response["object"] = "response"
            duration_ms = int((time.time() - t0) * 1000)
            usage = _codex_response_usage_for_openai(native_response)
            text = _maybe_strip_answer_tags(_codex_response_output_text(native_response)).strip()
            _active_requests -= 1
            _request_stats.record_success(duration_ms, usage)  # type: ignore[arg-type]
            _maybe_print_stats()
            log_mode = settings.effective_log_mode()
            if log_mode == "full" and text:
                if not _maybe_print_markdown(resp_id, "RESPONSE", text, duration_ms=duration_ms, usage=usage):  # type: ignore[arg-type]
                    usage_str = f" usage={usage}" if isinstance(usage, dict) else ""
                    logger.info("[%s] response status=200 duration_ms=%d chars=%d%s", resp_id, duration_ms, len(text), usage_str)
                    logger.info("[%s] RESPONSE:\n%s", resp_id, _truncate_for_log(text))
            elif not settings.log_render_markdown:
                usage_str = f" usage={usage}" if isinstance(usage, dict) else ""
                logger.info("[%s] response status=200 duration_ms=%d chars=%d%s", resp_id, duration_ms, len(text), usage_str)
            return JSONResponse(content=native_response, headers=response_headers)

    result = await chat_completions(chat_req, request, authorization)
    if isinstance(result, (JSONResponse, StreamingResponse)):
        if isinstance(result, JSONResponse) and result.status_code < 400:
            try:
                body = json.loads(result.body.decode("utf-8"))
            except Exception:
                return result
            if isinstance(body, dict) and body.get("object") == "chat.completion":
                converted = _chat_completion_to_responses(body)
                headers = extract_codex_usage_headers(result.headers)
                return JSONResponse(content=converted, headers=headers)
        return result
    if isinstance(result, dict):
        return _chat_completion_to_responses(result)
    return result


@app.post("/v1/messages/count_tokens")
async def anthropic_count_tokens(
    req: AnthropicCountTokensRequest,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    if not req.messages:
        return _anthropic_error("Missing messages for count_tokens request", status_code=422)
    return {
        "input_tokens": estimate_anthropic_input_tokens(req),
    }


@app.post("/v1/messages")
async def anthropic_messages(
    req: AnthropicMessagesRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    if not req.messages:
        return _anthropic_error("Missing messages for messages request", status_code=422)

    chat_req = anthropic_messages_to_chat_request(req)
    # Anthropic streams carry usage in message_delta; ask the chat stream for it.
    request.state.gateway_include_usage = True
    result = await chat_completions(chat_req, request, authorization)

    if isinstance(result, JSONResponse):
        if result.status_code >= 400:
            try:
                body = json.loads(result.body.decode("utf-8"))
            except Exception:
                body = result.body.decode("utf-8", errors="ignore")
            passthrough = {
                k: v
                for k, v in result.headers.items()
                if k.lower() in {"retry-after", "x-should-retry", "x-gateway-model-fallback"} or k.lower().startswith("x-codex-")
            }
            return _anthropic_error(
                _extract_error_message(body), status_code=result.status_code, headers=passthrough
            )

        try:
            body = json.loads(result.body.decode("utf-8"))
        except Exception:
            return _anthropic_error("Gateway returned an invalid JSON response", status_code=502)
        if not isinstance(body, dict):
            return _anthropic_error("Gateway returned an invalid response payload", status_code=502)
        return JSONResponse(
            status_code=result.status_code,
            content=openai_chat_completion_to_anthropic_message(body),
            # The body is re-encoded, so the inner length and type must not carry over.
            headers={
                k: v for k, v in result.headers.items() if k.lower() not in {"content-length", "content-type"}
            },
        )

    if isinstance(result, StreamingResponse):
        async def anthropic_sse_gen():
            async for event in openai_stream_to_anthropic_events(
                result.body_iterator,
                model=req.model,
                input_tokens_estimate=estimate_anthropic_input_tokens(req),
            ):
                yield event

        stream_headers = dict(result.headers)
        stream_headers.pop("content-length", None)
        return StreamingResponse(
            anthropic_sse_gen(),
            media_type="text/event-stream",
            headers=stream_headers,
        )

    if isinstance(result, dict):
        return openai_chat_completion_to_anthropic_message(result)

    return _anthropic_error("Gateway returned an unsupported response type", status_code=502)


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(
    req: ChatCompletionRequestCompat,
    request: Request,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    try:
        req = compat_chat_request_to_chat_request(req)
    except ValueError as e:
        return _openai_error(str(e), status_code=422)

    log_mode = settings.effective_log_mode()

    forced_provider = _normalize_provider(settings.provider)
    fallback_model = (
        _provider_default_model(forced_provider if forced_provider != "auto" else "codex") or settings.default_model
    )
    client_model = (req.model or "").strip()
    # If the operator forces a provider and disallows client model override, the client-provided
    # `model` is treated as a compatibility placeholder and ignored for backend selection.
    client_model_ignored = bool(forced_provider != "auto" and not settings.allow_client_model_override)
    requested_model = (fallback_model if client_model_ignored else (client_model or fallback_model)).strip()
    resolved_model = settings.model_aliases.get(requested_model, requested_model)
    parsed_provider, provider_model = _parse_provider_model(resolved_model)
    if settings.allow_client_provider_override or forced_provider == "auto":
        provider = parsed_provider
    else:
        # Operator forces a single provider for the whole gateway; ignore request-side provider prefixes.
        provider = forced_provider
        if not settings.allow_client_model_override:
            # Operator decides the provider model; ignore client-sent model strings.
            provider_model = None
    unlisted_model: str | None = None
    if provider == "codex" and provider_model and _codex_model_or_default(provider_model) is None:
        unlisted_model, provider_model = provider_model, None
        requested_model = settings.default_model
    _normalize_effort = _normalize_reasoning_effort
    request_effort_raw = _extract_reasoning_effort(req)
    request_effort = _normalize_effort(request_effort_raw)

    forced_effort_raw = (settings.force_reasoning_effort or "").strip() or None
    forced_effort = _normalize_effort(forced_effort_raw)

    default_effort_raw = (settings.model_reasoning_effort or "").strip() or None
    default_effort = _normalize_effort(default_effort_raw)

    # Final effort is always normalized to a supported value.
    reasoning_effort = forced_effort or request_effort or default_effort or "high"
    # Some providers take a single prompt string; Codex backend uses structured messages.
    prompt = _maybe_inject_automation_guard(messages_to_prompt(req.messages))
    if len(prompt) > settings.max_prompt_chars:
        return _openai_error(f"Prompt too large ({len(prompt)} chars)", status_code=413)

    codex_session_id = _extract_codex_session_id(req, request)
    codex_response_headers: dict[str, str] = {}
    if unlisted_model:
        codex_response_headers["X-Gateway-Model-Fallback"] = _fallback_header(unlisted_model, requested_model)
    tool_calls: list[dict[str, object]] | None = None

    created = int(time.time())
    resp_id = f"chatcmpl-{uuid.uuid4().hex}"
    t0 = time.time()

    image_urls = extract_image_urls(req.messages)
    file_inputs = extract_file_inputs(req.messages)
    use_claude_oauth = bool(provider == "claude" and settings.claude_use_oauth_api)
    use_gemini_cloudcode = bool(provider == "gemini" and settings.gemini_use_cloudcode_api)
    use_codex_backend = _should_use_codex_backend(
        provider=provider,
        use_codex_responses_api=settings.use_codex_responses_api,
        enable_image_input=settings.enable_image_input,
        has_image_urls=bool(image_urls),
        has_file_inputs=bool(file_inputs),
        stream=req.stream,
    )

    # Image generation cannot be streamed back through chat completions: the
    # base64 PNG arrives in a single `response.output_item.done` event after
    # the model finishes, with no usable token-stream. The streaming consumer
    # would silently drop it and the client would get an empty stream. Reject
    # the combo loudly instead of returning garbage.
    if (
        req.stream
        and provider == "codex"
        and use_codex_backend
        and settings.enable_image_gen
    ):
        return _openai_error(
            "image_generation is enabled on this gateway but streaming chat "
            "completions cannot return images. Re-send with stream=false, or "
            "disable image_generation (CODEX_ENABLE_IMAGE_GEN=0).",
            status_code=400,
        )

    sem = _get_semaphore()
    try:
        mode_label = "cli"
        if provider == "codex" and use_codex_backend:
            mode_label = "codex-responses"
        elif provider == "claude" and use_claude_oauth:
            mode_label = "claude-oauth"
        elif provider == "gemini" and use_gemini_cloudcode:
            mode_label = "gemini-cloudcode"

        effort_source = "default"
        if forced_effort:
            effort_source = "forced"
        elif request_effort:
            effort_source = "request"
        elif not default_effort:
            effort_source = "fallback"
        
        # Track concurrent requests
        global _active_requests
        _active_requests += 1
        
        # Print visual separator for easier request tracking
        if settings.log_render_markdown:
            _print_separator(resp_id, f"{provider}/{mode_label}", model=resolved_model)
        else:
            # Only show INFO log when not using rich panels
            logger.info(
                "[%s] ▶ model=%s provider=%s mode=%s stream=%s",
                resp_id,
                resolved_model,
                provider,
                mode_label,
                req.stream,
            )
        if settings.debug_log:
            eff = provider_model or _provider_default_model(provider) or "<default>"
            logger.info("[%s] provider_model effective=%s (client=%s)", resp_id, eff, provider_model or "<none>")
        req_meta_md, req_meta_plain = _format_request_metadata(
            req,
            resolved_model=resolved_model,
            provider=provider,
            mode_label=mode_label,
            reasoning_effort=reasoning_effort,
            effort_source=effort_source,
            request_effort_raw=request_effort_raw,
        )
        if settings.log_render_markdown:
            _maybe_print_markdown(resp_id, "REQUEST PARAMS", req_meta_md)
        else:
            logger.info("[%s] params %s", resp_id, _truncate_for_log(req_meta_plain))
        if settings.log_request_curl:
            payload = req.model_dump(exclude_none=True, mode="json")
            curl_cmd = _build_curl_command(
                url=str(request.url),
                authorization=authorization,
                payload=payload,
                stream=bool(req.stream),
            )
            if settings.log_render_markdown:
                _maybe_print_markdown(resp_id, "CURL", f"```bash\n{curl_cmd}\n```")
            else:
                logger.info("[%s] curl:\n%s", resp_id, curl_cmd)
        if log_mode == "qa":
            # Collect all user messages (not just the last one)
            user_messages = []
            for m in req.messages:
                if m.role == "user":
                    content = normalize_message_content(m.content)
                    if content:
                        user_messages.append(content)
            # Also check for system message that might contain instructions
            system_parts = []
            for m in req.messages:
                if m.role == "system":
                    content = normalize_message_content(m.content)
                    if content:
                        system_parts.append(content)
            
            # Combine system + user messages with better formatting
            q_parts = []
            if system_parts:
                # Use markdown header + blockquote for system message
                sys_content = "\n".join(system_parts)
                q_parts.append(f"**🔧 System**\n\n> {sys_content.replace(chr(10), chr(10) + '> ')}")
            if user_messages:
                # Use markdown header for user message
                user_content = "\n".join(user_messages)
                q_parts.append(f"**👤 User**\n\n{user_content}")
            
            q = "\n\n---\n\n".join(q_parts) if q_parts else ""
            if q:
                # Store question for later pairing with answer (avoids interleaving in high concurrency)
                _pending_questions[resp_id] = q
        elif log_mode == "full":
            logger.info("[%s] PROMPT:\n%s", resp_id, _truncate_for_log(prompt))

        tmpdir: tempfile.TemporaryDirectory | None = None
        image_files: list[str] = []
        if provider == "codex":
            if use_codex_backend:
                # No temp files needed; Codex backend accepts data: URLs directly.
                if (log_mode == "full" and image_urls) or (settings.log_events and image_urls):
                    for idx, url in enumerate(image_urls[-max(settings.max_image_count, 0) :]):
                        try:
                            data, ext = _decode_data_url(url)
                            size = len(data)
                        except Exception:
                            ext, size = "bin", -1
                        logger.info("[%s] image[%d] ext=%s bytes=%d", resp_id, idx, ext, size)
                    logger.info("[%s] decoded_images=%d", resp_id, len(image_urls))
            else:
                try:
                    tmpdir, image_files = _materialize_request_images(req, resp_id=resp_id)
                except HTTPException:
                    raise
                except Exception as e:
                    return _openai_error(f"Failed to decode image input: {e}", status_code=400)

                if (log_mode == "full" and image_files) or (settings.log_events and image_files):
                    for idx, path in enumerate(image_files):
                        try:
                            size = os.path.getsize(path)
                        except OSError:
                            size = -1
                        ext = os.path.splitext(path)[1].lstrip(".") or "bin"
                        logger.info("[%s] image[%d] ext=%s bytes=%d", resp_id, idx, ext, size)
                    logger.info("[%s] decoded_images=%d", resp_id, len(image_files))

        def _capture_codex_headers(headers: dict[str, str]) -> None:
            if not headers:
                return
            codex_response_headers.update(extract_codex_usage_headers(headers))

        def _evt_log(evt: dict) -> None:
            if not settings.log_events:
                return
            t = evt.get("type")
            if isinstance(t, str) and t.startswith("response."):
                _log_codex_responses_event(resp_id, evt)
                return
            if t == "thread.started":
                logger.info("[%s] codex %s thread_id=%s", resp_id, t, evt.get("thread_id"))
                return
            if t in {"turn.started", "turn.completed", "turn.failed"}:
                extra = ""
                if t == "turn.completed" and isinstance(evt.get("usage"), dict):
                    u = evt["usage"]
                    extra = f" usage={u}"
                logger.info("[%s] codex %s%s", resp_id, t, extra)
                return
            if t == "error":
                logger.error("[%s] codex error: %s", resp_id, _truncate_for_log(str(evt.get("message") or "")))
                return
            if t in {"item.started", "item.completed"}:
                item = evt.get("item") or {}
                itype = item.get("type")
                if itype == "command_execution":
                    cmd = item.get("command") or ""
                    status = item.get("status") or ""
                    exit_code = item.get("exit_code")
                    logger.info("[%s] codex %s command status=%s exit=%s cmd=%s", resp_id, t, status, exit_code, cmd)
                    out = item.get("aggregated_output")
                    if isinstance(out, str) and out.strip():
                        logger.info("[%s] codex command output:\n%s", resp_id, _truncate_for_log(out))
                    return
                if itype == "file_change":
                    changes = item.get("changes") or []
                    paths: list[str] = []
                    if isinstance(changes, list):
                        for ch in changes:
                            if isinstance(ch, dict) and isinstance(ch.get("path"), str):
                                kind = ch.get("kind")
                                if isinstance(kind, str) and kind:
                                    paths.append(f"{kind}:{ch['path']}")
                                else:
                                    paths.append(ch["path"])
                    logger.info("[%s] codex %s file_change %s", resp_id, t, ", ".join(paths)[: settings.log_max_chars])
                    return
                if itype == "mcp_tool_call":
                    server = item.get("server")
                    tool = item.get("tool")
                    status = item.get("status")
                    logger.info(
                        "[%s] codex %s mcp_tool_call server=%s tool=%s status=%s",
                        resp_id,
                        t,
                        server,
                        tool,
                        status,
                    )
                    args = item.get("arguments")
                    if args:
                        try:
                            dumped = json.dumps(args, ensure_ascii=False, default=str)
                        except Exception:
                            dumped = str(args)
                        logger.info("[%s] codex mcp_tool_call args:\n%s", resp_id, _truncate_for_log(dumped))
                    err = item.get("error")
                    if err:
                        try:
                            dumped = json.dumps(err, ensure_ascii=False, default=str)
                        except Exception:
                            dumped = str(err)
                        logger.warning("[%s] codex mcp_tool_call error:\n%s", resp_id, _truncate_for_log(dumped))
                    result = item.get("result")
                    if result:
                        try:
                            dumped = json.dumps(result, ensure_ascii=False, default=str)
                        except Exception:
                            dumped = str(result)
                        logger.info("[%s] codex mcp_tool_call result:\n%s", resp_id, _truncate_for_log(dumped))
                    return
                if itype == "agent_message":
                    text = _maybe_strip_answer_tags(str(item.get("text") or ""))
                    logger.info("[%s] codex %s agent_message_chars=%d", resp_id, t, len(text))
                    logger.info("[%s] codex agent_message:\n%s", resp_id, _truncate_for_log(text))
                    return
                if itype == "reasoning":
                    r = item.get("text") or ""
                    logger.info("[%s] codex %s reasoning_chars=%d", resp_id, t, len(str(r)))
                    return
                logger.info("[%s] codex %s item_type=%s", resp_id, t, itype)
                return

        def _stderr_log(line: str) -> None:
            if not settings.log_events:
                return
            logger.warning("[%s] codex stderr: %s", resp_id, _truncate_for_log(line))

        if not req.stream:
            usage: dict[str, int] | None = None
            try:
                async with sem:
                    if provider == "codex":
                        codex_model = provider_model or settings.default_model

                        async def _run_codex_once(model_id: str):
                            if use_codex_backend:
                                auth = await load_fresh_codex_auth(
                                    codex_cli_home=settings.codex_cli_home, timeout_seconds=min(settings.timeout_seconds, 30)
                                )
                                token = auth.api_key or auth.access_token
                                if not token:
                                    raise RuntimeError(
                                        "Missing Codex auth token (run `codex login` to create ~/.codex/auth.json)."
                                    )
                                headers = build_codex_headers(
                                    token=token,
                                    account_id=auth.account_id,
                                    session_id=codex_session_id,
                                    version=settings.codex_responses_version,
                                    user_agent=settings.codex_responses_user_agent,
                                )
                                backend_req = req.model_copy(
                                    update={"model": model_id, "messages": _maybe_inject_automation_guard_messages(req.messages)}
                                )
                                payload = convert_chat_completions_to_codex_responses(
                                    backend_req,
                                    model_name=model_id,
                                    force_stream=True,
                                    reasoning_effort_override=reasoning_effort,
                                    **_codex_model_kwargs(model_id),
                                    allow_tools=settings.codex_allow_tools,
                                    enable_search=settings.enable_search,
                                    enable_image_gen=settings.enable_image_gen,
                                )
                                _codex_session_header(headers, payload, codex_session_id)
                                events = iter_codex_responses_events(
                                    base_url=settings.codex_responses_base_url,
                                    headers=headers,
                                    payload=payload,
                                    timeout_seconds=settings.timeout_seconds,
                                    event_callback=_evt_log if settings.log_events else None,
                                    response_headers_cb=_capture_codex_headers,
                                )
                                text, usage, tool_calls, images = await collect_codex_responses_text_and_usage(events)
                                if images:
                                    md_parts = []
                                    for idx, img in enumerate(images):
                                        fmt = img.get("output_format") or "png"
                                        rp = img.get("revised_prompt") or f"image {idx + 1}"
                                        alt = _md_escape_alt(rp)
                                        md_parts.append(
                                            f"![{alt}](data:image/{fmt};base64,{img['b64_json']})"
                                        )
                                    embedded = "\n\n".join(md_parts)
                                    text = (text + "\n\n" + embedded) if text else embedded
                                # Re-wrap usage into the same shape as codex exec path.
                                return type(
                                    "BackendResult",
                                    (),
                                    {"text": text, "usage": usage, "tool_calls": tool_calls, "images": images},
                                )()

                            events = iter_codex_events(
                                prompt=prompt,
                                model=model_id,
                                cd=settings.workspace,
                                images=image_files,
                                disable_shell_tool=settings.disable_shell_tool,
                                disable_view_image_tool=settings.disable_view_image_tool,
                                sandbox=settings.sandbox,
                                skip_git_repo_check=settings.skip_git_repo_check,
                                model_reasoning_effort=("low" if reasoning_effort == "lowest" else reasoning_effort),
                                approval_policy=settings.approval_policy,
                                enable_search=settings.enable_search,
                                add_dirs=settings.add_dirs,
                                codex_cli_home=settings.codex_cli_home,
                                timeout_seconds=settings.timeout_seconds,
                                stream_limit=settings.subprocess_stream_limit,
                                event_callback=_evt_log,
                                stderr_callback=_stderr_log,
                            )
                            return await collect_codex_text_and_usage_from_events(events)

                        tried_models: set[str] = {codex_model}
                        auth_retried = False
                        attempt_model = codex_model
                        while True:
                            try:
                                result = await _run_codex_once(attempt_model)
                                break
                            except Exception as e:
                                # If Codex backend auth expired, refresh and retry once.
                                if use_codex_backend and not auth_retried and _is_codex_auth_error(e):
                                    auth_retried = True
                                    await maybe_refresh_codex_auth(
                                        codex_cli_home=settings.codex_cli_home,
                                        timeout_seconds=min(settings.timeout_seconds, 30),
                                    )
                                    continue
                                if _looks_like_unsupported_model_error(str(e)):
                                    next_model = await _next_codex_model_after_unsupported(
                                        resp_id, attempt_model, tried_models
                                    )
                                    if next_model:
                                        attempt_model = next_model
                                        continue
                                raise
                        if attempt_model != codex_model:
                            # Say which model actually answered.
                            codex_response_headers["X-Gateway-Model-Fallback"] = _fallback_header(codex_model, attempt_model)
                            requested_model = attempt_model
                        text = result.text
                        usage = result.usage
                        tool_calls = getattr(result, "tool_calls", None)
                    elif provider == "cursor-agent":
                        cursor_model = provider_model or settings.cursor_agent_model or "auto"
                        if settings.log_events:
                            src = "request" if provider_model else ("env" if settings.cursor_agent_model else "default")
                            logger.info("[%s] cursor-agent model=%s model_src=%s", resp_id, cursor_model, src)
                        cursor_workspace = settings.cursor_agent_workspace or settings.workspace
                        cmd = [
                            settings.cursor_agent_bin,
                            "-p",
                            "--output-format",
                            "stream-json",
                            "--workspace",
                            cursor_workspace,
                            "--force",
                            "--trust",
                            "--approve-mcps",
                        ]
                        if settings.cursor_agent_disable_indexing:
                            cmd.append("--disable-indexing")
                        if settings.cursor_agent_extra_args:
                            cmd.extend(settings.cursor_agent_extra_args)
                        if settings.cursor_agent_api_key:
                            cmd.extend(["--api-key", settings.cursor_agent_api_key])
                        if cursor_model:
                            cmd.extend(["--model", cursor_model])
                        if settings.cursor_agent_stream_partial_output:
                            cmd.append("--stream-partial-output")
                        cmd.append(prompt)
                        if settings.log_events:
                            logger.info("[%s] cursor-agent cmd=%s", resp_id, " ".join(cmd[:12] + (["..."] if len(cmd) > 12 else [])))

                        assembler = TextAssembler()
                        fallback_text: str | None = None
                        reported_model: str | None = None
                        async for evt in iter_stream_json_events(
                            cmd=cmd,
                            env=None,
                            timeout_seconds=settings.timeout_seconds,
                            stream_limit=settings.subprocess_stream_limit,
                            event_callback=_evt_log,
                            stderr_callback=_stderr_log,
                        ):
                            if (
                                reported_model is None
                                and evt.get("type") == "system"
                                and evt.get("subtype") == "init"
                                and isinstance(evt.get("model"), str)
                            ):
                                reported_model = evt["model"]
                                if settings.log_events:
                                    logger.info(
                                        "[%s] cursor-agent init model=%s apiKeySource=%s permissionMode=%s session_id=%s",
                                        resp_id,
                                        reported_model,
                                        evt.get("apiKeySource"),
                                        evt.get("permissionMode"),
                                        evt.get("session_id"),
                                    )
                            extract_cursor_agent_delta(evt, assembler)
                            if evt.get("type") == "result" and isinstance(evt.get("result"), str):
                                fallback_text = evt["result"]
                        text = assembler.text or (fallback_text or "")
                    elif provider == "claude":
                        claude_model = provider_model or settings.claude_model or "sonnet"
                        if use_claude_oauth:
                            if settings.log_events:
                                logger.info(
                                    "[%s] claude-oauth url=%s/v1/messages model=%s creds=%s",
                                    resp_id,
                                    settings.claude_api_base_url,
                                    claude_model,
                                    settings.claude_oauth_creds_path,
                                )
                            msgs = _maybe_inject_automation_guard_messages(req.messages)
                            # model_copy keeps tools, tool_choice and the other extra fields.
                            req2 = req.model_copy(update={"messages": msgs})
                            text, usage, oauth_calls = await claude_oauth_generate(req=req2, model_name=claude_model)
                            tool_calls = oauth_calls or None
                        else:
                            cmd = [
                                settings.claude_bin,
                                "--verbose",
                                "-p",
                                "--output-format",
                                "stream-json",
                                "--add-dir",
                                settings.workspace,
                            ]
                            for d in settings.add_dirs:
                                cmd.extend(["--add-dir", d])
                            if claude_model:
                                cmd.extend(["--model", claude_model])
                            cmd.append("--")
                            cmd.append(prompt)

                            assembler = TextAssembler()
                            fallback_text = None
                            async for evt in iter_stream_json_events(
                                cmd=cmd,
                                env=None,
                                timeout_seconds=settings.timeout_seconds,
                                stream_limit=settings.subprocess_stream_limit,
                                event_callback=_evt_log,
                                stderr_callback=_stderr_log,
                            ):
                                extract_claude_delta(evt, assembler)
                                maybe_usage = extract_usage_from_claude_result(evt)
                                if maybe_usage:
                                    usage = maybe_usage
                                if evt.get("type") == "result" and isinstance(evt.get("result"), str):
                                    fallback_text = evt["result"]
                            text = assembler.text or (fallback_text or "")
                    elif provider == "gemini":
                        gemini_model = provider_model or settings.gemini_model or "gemini-3-flash-preview"
                        if use_gemini_cloudcode:
                            if settings.log_events:
                                logger.info(
                                    "[%s] gemini-cloudcode url=%s/v1internal:generateContent model=%s creds=%s",
                                    resp_id,
                                    settings.gemini_cloudcode_base_url,
                                    gemini_model,
                                    settings.gemini_oauth_creds_path,
                                )
                            msgs = _maybe_inject_automation_guard_messages(req.messages)
                            req2 = req.model_copy(update={"messages": msgs})
                            text, usage, cloudcode_calls = await gemini_cloudcode_generate(
                                req2,
                                model_name=gemini_model,
                                reasoning_effort=reasoning_effort,
                                timeout_seconds=settings.timeout_seconds,
                            )
                            tool_calls = cloudcode_calls or None
                        else:
                            cmd = [settings.gemini_bin, "-o", "stream-json"]
                            if gemini_model:
                                cmd.extend(["-m", gemini_model])
                            cmd.append(prompt)

                            assembler = TextAssembler()
                            async for evt in iter_stream_json_events(
                                cmd=cmd,
                                env=None,
                                timeout_seconds=settings.timeout_seconds,
                                stream_limit=settings.subprocess_stream_limit,
                                event_callback=_evt_log,
                                stderr_callback=_stderr_log,
                            ):
                                extract_gemini_delta(evt, assembler)
                                maybe_usage = extract_usage_from_gemini_result(evt)
                                if maybe_usage:
                                    usage = maybe_usage
                            text = assembler.text
                    else:
                        raise RuntimeError(f"Unknown provider: {provider}")
            finally:
                if tmpdir is not None:
                    tmpdir.cleanup()

            text = _maybe_strip_answer_tags(text).strip()
            duration_ms = int((time.time() - t0) * 1000)
            
            # Record stats and decrement active count
            _active_requests -= 1
            _request_stats.record_success(duration_ms, usage)
            _maybe_print_stats()
            
            if log_mode == "qa" and text:
                # Retrieve stored question and print Q+A together
                stored_q = _pending_questions.pop(resp_id, "")
                if not _print_qa_together(resp_id, stored_q, text, duration_ms=duration_ms, usage=usage):
                    # Fallback to plain logging
                    usage_str = f" usage={usage}" if isinstance(usage, dict) else ""
                    logger.info("[%s] response status=200 duration_ms=%d chars=%d%s", resp_id, duration_ms, len(text), usage_str)
                    if stored_q:
                        logger.info("[%s] Q:\n%s", resp_id, _truncate_for_log(stored_q))
                    logger.info("[%s] A:\n%s", resp_id, _truncate_for_log(text))
            elif log_mode == "full" and text:
                _pending_questions.pop(resp_id, None)  # Clean up
                if not _maybe_print_markdown(resp_id, "RESPONSE", text, duration_ms=duration_ms, usage=usage):
                    usage_str = f" usage={usage}" if isinstance(usage, dict) else ""
                    logger.info("[%s] response status=200 duration_ms=%d chars=%d%s", resp_id, duration_ms, len(text), usage_str)
                    logger.info("[%s] RESPONSE:\n%s", resp_id, _truncate_for_log(text))
            elif not settings.log_render_markdown:
                _pending_questions.pop(resp_id, None)  # Clean up
                # Only log summary when not using rich panels
                usage_str = f" usage={usage}" if isinstance(usage, dict) else ""
                logger.info("[%s] response status=200 duration_ms=%d chars=%d%s", resp_id, duration_ms, len(text), usage_str)
            finish_reason = "tool_calls" if tool_calls else "stop"
            message: dict = {"role": "assistant", "content": text}
            if tool_calls:
                message["tool_calls"] = tool_calls

            response: dict = {
                "id": resp_id,
                "object": "chat.completion",
                "created": created,
                "model": requested_model,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
            }
            if usage is not None:
                response["usage"] = usage
            if codex_response_headers:
                return JSONResponse(content=response, headers=codex_response_headers)
            return response

        async def _start_codex_backend_events(codex_model: str):
            """Open the Codex backend stream and read its first event, so HTTP errors
            (429 / 401 / unsupported model) surface before we answer the client with 200."""
            auth = await load_fresh_codex_auth(
                codex_cli_home=settings.codex_cli_home, timeout_seconds=min(settings.timeout_seconds, 30)
            )
            token = auth.api_key or auth.access_token
            if not token:
                # Best-effort refresh (e.g. first-time login) before failing.
                await maybe_refresh_codex_auth(
                    codex_cli_home=settings.codex_cli_home,
                    timeout_seconds=min(settings.timeout_seconds, 30),
                )
                auth = load_codex_auth(codex_cli_home=settings.codex_cli_home)
                token = auth.api_key or auth.access_token
            if not token:
                raise RuntimeError("Missing Codex auth token (run `codex login` to create ~/.codex/auth.json).")
            headers = build_codex_headers(
                token=token,
                account_id=auth.account_id,
                session_id=codex_session_id,
                version=settings.codex_responses_version,
                user_agent=settings.codex_responses_user_agent,
            )
            backend_req = req.model_copy(
                update={
                    "model": codex_model,
                    "messages": _maybe_inject_automation_guard_messages(req.messages),
                }
            )
            payload = convert_chat_completions_to_codex_responses(
                backend_req,
                model_name=codex_model,
                force_stream=True,
                reasoning_effort_override=reasoning_effort,
                **_codex_model_kwargs(codex_model),
                allow_tools=settings.codex_allow_tools,
                enable_search=settings.enable_search,
                enable_image_gen=settings.enable_image_gen,
            )
            _codex_session_header(headers, payload, codex_session_id)

            def _capture_headers(h: dict[str, str]) -> None:
                codex_response_headers.update(extract_codex_usage_headers(h))

            upstream = iter_codex_responses_events(
                base_url=settings.codex_responses_base_url,
                headers=headers,
                payload=payload,
                timeout_seconds=settings.timeout_seconds,
                event_callback=_evt_log if settings.log_events else None,
                response_headers_cb=_capture_headers,
            )
            it = upstream.__aiter__()
            first_evt: dict | None
            try:
                first_evt = await it.__anext__()
            except StopAsyncIteration:
                first_evt = None
            except BaseException:
                with suppress(Exception):
                    await it.aclose()
                raise

            async def _chained():
                try:
                    if first_evt is not None:
                        yield first_evt
                        async for e in it:
                            yield e
                finally:
                    with suppress(Exception):
                        await it.aclose()

            return _chained()

        async def _open_codex_backend_stream(first_model: str):
            tried: set[str] = {first_model}
            auth_retried = False
            model = first_model
            while True:
                try:
                    return model, await _start_codex_backend_events(model)
                except Exception as e:
                    if not auth_retried and _is_codex_auth_error(e):
                        auth_retried = True
                        await maybe_refresh_codex_auth(
                            codex_cli_home=settings.codex_cli_home,
                            timeout_seconds=min(settings.timeout_seconds, 30),
                        )
                        continue
                    if _looks_like_unsupported_model_error(str(e)):
                        next_model = await _next_codex_model_after_unsupported(resp_id, model, tried)
                        if next_model:
                            model = next_model
                            continue
                    raise

        prefetched_events = None
        prefetched_model: str | None = None
        if provider == "codex" and use_codex_backend:
            stream_first_model = provider_model or settings.default_model
            prefetched_model, prefetched_events = await _open_codex_backend_stream(stream_first_model)
            if prefetched_model != stream_first_model:
                codex_response_headers["X-Gateway-Model-Fallback"] = _fallback_header(stream_first_model, prefetched_model)
                requested_model = prefetched_model

        include_usage = _wants_stream_usage(req, request)

        async def sse_gen():
            global _active_requests
            assembled_text = ""
            stream_usage: dict[str, object] | None = None
            stream_tool_calls: list[dict[str, object]] | None = None
            stream_failed = False
            stream_finish_reason: str | None = None
            stream_completed = False
            stream_tool_items: dict[str, dict] = {}
            try:
                async with sem:
                    # initial role chunk
                    first = {
                        "id": resp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": requested_model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
                    keepalive = max(settings.sse_keepalive_seconds, 0)
                    attempt_models: list[str | None]
                    if provider == "codex" and use_codex_backend:
                        # Model recovery already happened when the stream was opened.
                        attempt_models = [prefetched_model]
                    elif provider == "codex":
                        first_model = provider_model or settings.default_model
                        fallback_model = settings.default_model
                        attempt_models = [first_model]
                        if settings.codex_model_fallback and first_model != fallback_model:
                            attempt_models.append(fallback_model)
                    else:
                        attempt_models = [provider_model]

                    for attempt_idx, attempt_model in enumerate(attempt_models):
                        if provider == "codex":
                            codex_model = attempt_model or settings.default_model
                            if use_codex_backend:
                                events = prefetched_events
                            else:
                                events = iter_codex_events(
                                    prompt=prompt,
                                    model=codex_model,
                                    cd=settings.workspace,
                                    images=image_files,
                                    disable_shell_tool=settings.disable_shell_tool,
                                    disable_view_image_tool=settings.disable_view_image_tool,
                                    sandbox=settings.sandbox,
                                    skip_git_repo_check=settings.skip_git_repo_check,
                                    model_reasoning_effort=("low" if reasoning_effort == "lowest" else reasoning_effort),
                                    approval_policy=settings.approval_policy,
                                    enable_search=settings.enable_search,
                                    add_dirs=settings.add_dirs,
                                    codex_cli_home=settings.codex_cli_home,
                                    timeout_seconds=settings.timeout_seconds,
                                    stream_limit=settings.subprocess_stream_limit,
                                    event_callback=_evt_log,
                                    stderr_callback=_stderr_log,
                                )
                        elif provider == "cursor-agent":
                            cursor_model = provider_model or settings.cursor_agent_model or "auto"
                            cursor_init_logged = False
                            if settings.log_events:
                                src = "request" if provider_model else ("env" if settings.cursor_agent_model else "default")
                                logger.info("[%s] cursor-agent model=%s model_src=%s", resp_id, cursor_model, src)
                            cursor_workspace = settings.cursor_agent_workspace or settings.workspace
                            cmd = [
                                settings.cursor_agent_bin,
                                "-p",
                                "--output-format",
                                "stream-json",
                                "--workspace",
                                cursor_workspace,
                                "--force",
                                "--trust",
                                "--approve-mcps",
                            ]
                            if settings.cursor_agent_disable_indexing:
                                cmd.append("--disable-indexing")
                            if settings.cursor_agent_extra_args:
                                cmd.extend(settings.cursor_agent_extra_args)
                            if settings.cursor_agent_api_key:
                                cmd.extend(["--api-key", settings.cursor_agent_api_key])
                            if cursor_model:
                                cmd.extend(["--model", cursor_model])
                            if settings.cursor_agent_stream_partial_output:
                                cmd.append("--stream-partial-output")
                            cmd.append(prompt)
                            if settings.log_events:
                                logger.info("[%s] cursor-agent cmd=%s", resp_id, " ".join(cmd[:12] + (["..."] if len(cmd) > 12 else [])))
                            events = iter_stream_json_events(
                                cmd=cmd,
                                env=None,
                                timeout_seconds=settings.timeout_seconds,
                                stream_limit=settings.subprocess_stream_limit,
                                event_callback=_evt_log,
                                stderr_callback=_stderr_log,
                            )
                        elif provider == "claude":
                            claude_model = provider_model or settings.claude_model or "sonnet"
                            if use_claude_oauth:
                                if settings.log_events:
                                    logger.info(
                                        "[%s] claude-oauth url=%s/v1/messages model=%s creds=%s",
                                        resp_id,
                                        settings.claude_api_base_url,
                                        claude_model,
                                        settings.claude_oauth_creds_path,
                                    )
                                msgs = _maybe_inject_automation_guard_messages(req.messages)
                                req2 = req.model_copy(update={"messages": msgs})
                                events = iter_claude_oauth_events(req=req2, model_name=claude_model)
                            else:
                                cmd = [
                                    settings.claude_bin,
                                    "--verbose",
                                    "-p",
                                    "--output-format",
                                    "stream-json",
                                    "--add-dir",
                                    settings.workspace,
                                ]
                                for d in settings.add_dirs:
                                    cmd.extend(["--add-dir", d])
                                if claude_model:
                                    cmd.extend(["--model", claude_model])
                                cmd.append("--")
                                cmd.append(prompt)
                                events = iter_stream_json_events(
                                    cmd=cmd,
                                    env=None,
                                    timeout_seconds=settings.timeout_seconds,
                                    stream_limit=settings.subprocess_stream_limit,
                                    event_callback=_evt_log,
                                    stderr_callback=_stderr_log,
                                )
                        elif provider == "gemini":
                            gemini_model = provider_model or settings.gemini_model or "gemini-3-flash-preview"
                            if use_gemini_cloudcode:
                                if settings.log_events:
                                    logger.info(
                                        "[%s] gemini-cloudcode url=%s/v1internal:streamGenerateContent?alt=sse model=%s creds=%s",
                                        resp_id,
                                        settings.gemini_cloudcode_base_url,
                                        gemini_model,
                                        settings.gemini_oauth_creds_path,
                                    )
                                msgs = _maybe_inject_automation_guard_messages(req.messages)
                                req2 = req.model_copy(update={"messages": msgs})
                                events = iter_gemini_cloudcode_events(
                                    req2,
                                    model_name=gemini_model,
                                    reasoning_effort=reasoning_effort,
                                    timeout_seconds=settings.timeout_seconds,
                                    event_callback=_evt_log if settings.log_events else None,
                                )
                            else:
                                cmd = [settings.gemini_bin, "-o", "stream-json"]
                                if gemini_model:
                                    cmd.extend(["-m", gemini_model])
                                cmd.append(prompt)
                                events = iter_stream_json_events(
                                    cmd=cmd,
                                    env=None,
                                    timeout_seconds=settings.timeout_seconds,
                                    stream_limit=settings.subprocess_stream_limit,
                                    event_callback=_evt_log,
                                    stderr_callback=_stderr_log,
                                )
                        else:
                            raise RuntimeError(f"Unknown provider: {provider}")

                        queue: asyncio.Queue[dict | None] = asyncio.Queue()
                        assembler = TextAssembler()
                        sent_content = False
                        should_retry = False

                        async def _pump_events() -> None:
                            try:
                                async with aclosing(events):
                                    async for evt in events:
                                        await queue.put(evt)
                            except Exception as e:
                                await queue.put({"_gateway_error": str(e), "_gateway_exc": e})
                            finally:
                                await queue.put(None)

                        pump_task = asyncio.create_task(_pump_events())
                        try:
                            while True:
                                if await request.is_disconnected():
                                    return

                                try:
                                    if keepalive > 0:
                                        evt = await asyncio.wait_for(queue.get(), timeout=keepalive)
                                    else:
                                        evt = await queue.get()
                                except (asyncio.TimeoutError, TimeoutError):
                                    yield ": ping\n\n"
                                    continue

                                if evt is None:
                                    break

                                if isinstance(evt, dict) and evt.get("_gateway_error"):
                                    msg = str(evt.get("_gateway_error") or "")
                                    if (
                                        provider == "codex"
                                        and attempt_idx == 0
                                        and len(attempt_models) > 1
                                        and not sent_content
                                        and _looks_like_unsupported_model_error(msg)
                                    ):
                                        logger.warning(
                                            "[%s] codex model unsupported: %s -> fallback=%s",
                                            resp_id,
                                            attempt_models[0],
                                            attempt_models[1],
                                        )
                                        should_retry = True
                                        break

                                    if msg:
                                        exc = evt.get("_gateway_exc")
                                        status, code, _ = (
                                            _error_meta(exc) if isinstance(exc, BaseException) else (None, None, {})
                                        )
                                        status = status or _extract_upstream_status_code(RuntimeError(msg)) or 500
                                        stream_failed = True
                                        yield _stream_error_event(resp_id, msg, status, code)
                                    break

                                if provider == "codex" and use_codex_backend and isinstance(evt, dict):
                                    stream_err = codex_stream_error_from_event(evt)
                                    if stream_err is not None:
                                        stream_failed = True
                                        yield _stream_error_event(
                                            resp_id, str(stream_err), stream_err.status_code, stream_err.error_code
                                        )
                                        break

                                delta = ""
                                if provider == "codex":
                                    if use_codex_backend:
                                        if evt.get("type") == "response.output_text.delta" and isinstance(
                                            evt.get("delta"), str
                                        ):
                                            delta = _maybe_strip_answer_tags(evt["delta"])
                                        # Some short responses arrive only as a final "done" event.
                                        if (
                                            not delta
                                            and not sent_content
                                            and evt.get("type") == "response.output_text.done"
                                            and isinstance(evt.get("text"), str)
                                        ):
                                            delta = _maybe_strip_answer_tags(evt["text"])
                                        if evt.get("type") == "response.output_item.done" and isinstance(
                                            evt.get("item"), dict
                                        ):
                                            for call in extract_codex_tool_calls({"output": [evt["item"]]}):
                                                stream_tool_items[call["id"]] = call
                                        if evt.get("type") == "response.incomplete":
                                            resp = evt.get("response") or {}
                                            details = resp.get("incomplete_details") if isinstance(resp, dict) else None
                                            reason = details.get("reason") if isinstance(details, dict) else None
                                            stream_finish_reason = (
                                                "content_filter" if reason == "content_filter" else "length"
                                            )
                                            stream_completed = True
                                        if evt.get("type") in {"response.completed", "response.incomplete"}:
                                            stream_completed = True
                                            resp = evt.get("response") or {}
                                            u = resp.get("usage") if isinstance(resp, dict) else None
                                            if isinstance(u, dict):
                                                prompt_tokens = int(u.get("input_tokens") or 0)
                                                completion_tokens = int(u.get("output_tokens") or 0)
                                                stream_usage = {
                                                    "prompt_tokens": prompt_tokens,
                                                    "completion_tokens": completion_tokens,
                                                    "total_tokens": prompt_tokens + completion_tokens,
                                                    "prompt_tokens_details": u.get("input_tokens_details")
                                                    if isinstance(u.get("input_tokens_details"), dict)
                                                    else {},
                                                    "completion_tokens_details": u.get("output_tokens_details")
                                                    if isinstance(u.get("output_tokens_details"), dict)
                                                    else {},
                                                }
                                            if isinstance(resp, dict):
                                                parsed_calls = extract_codex_tool_calls(resp)
                                                if parsed_calls:
                                                    stream_tool_calls = parsed_calls
                                                elif stream_tool_items:
                                                    # Completion events can omit items already sent as done.
                                                    stream_tool_calls = list(stream_tool_items.values())
                                            break
                                    else:
                                        if evt.get("type") == "item.completed":
                                            item = evt.get("item") or {}
                                            if item.get("type") == "agent_message":
                                                delta = _maybe_strip_answer_tags(str(item.get("text") or ""))
                                elif provider == "cursor-agent":
                                    if (
                                        not cursor_init_logged
                                        and isinstance(evt, dict)
                                        and evt.get("type") == "system"
                                        and evt.get("subtype") == "init"
                                        and isinstance(evt.get("model"), str)
                                    ):
                                        cursor_init_logged = True
                                        if settings.log_events:
                                            logger.info(
                                                "[%s] cursor-agent init model=%s apiKeySource=%s permissionMode=%s session_id=%s",
                                                resp_id,
                                                evt.get("model"),
                                                evt.get("apiKeySource"),
                                                evt.get("permissionMode"),
                                                evt.get("session_id"),
                                            )
                                    delta = _maybe_strip_answer_tags(extract_cursor_agent_delta(evt, assembler))
                                elif isinstance(evt, dict) and evt.get("type") == "tool_call" and isinstance(
                                    evt.get("call"), dict
                                ):
                                    # Claude / Gemini API tool calls, sent with the finish chunk.
                                    stream_tool_items[str(evt["call"].get("id"))] = evt["call"]
                                elif provider == "claude":
                                    delta = _maybe_strip_answer_tags(extract_claude_delta(evt, assembler))
                                elif provider == "gemini":
                                    delta = _maybe_strip_answer_tags(extract_gemini_delta(evt, assembler))

                                if delta:
                                    sent_content = True
                                    assembled_text += delta
                                    if settings.log_stream_inline:
                                        _stream_inline_append(resp_id, delta)
                                    elif settings.log_stream_deltas:
                                        logger.info("[%s] stream delta: %s", resp_id, _inline_log_text(delta))
                                    chunk = {
                                        "id": resp_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": requested_model,
                                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                                    }
                                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        finally:
                            pump_task.cancel()
                            with suppress(asyncio.CancelledError):
                                await pump_task

                        if should_retry:
                            continue
                        break

                    if not stream_failed and provider == "codex" and use_codex_backend and not stream_completed:
                        if await request.is_disconnected():
                            return
                        stream_failed = True
                        yield _stream_error_event(
                            resp_id, "codex responses stream ended before completion", 502, "upstream_incomplete"
                        )
                    if stream_failed:
                        # The error event ends the stream; no finish chunk, so clients don't
                        # mistake a failed reply for a complete one.
                        return

                    if not stream_tool_calls and stream_tool_items:
                        stream_tool_calls = list(stream_tool_items.values())
                    end = {
                        "id": resp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": requested_model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "tool_calls"
                                if stream_tool_calls
                                else (stream_finish_reason or "stop"),
                            }
                        ],
                    }
                    if stream_tool_calls:
                        tool_chunk = {
                            "id": resp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": requested_model,
                            "choices": [
                                {
                                    "index": 0,
                                    # Chat Completions stream deltas carry each call's position;
                                    # SDKs join argument fragments by it.
                                    "delta": {
                                        "tool_calls": [
                                            {"index": i, **call} for i, call in enumerate(stream_tool_calls)
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(tool_chunk, ensure_ascii=False)}\n\n"
                    yield f"data: {json.dumps(end, ensure_ascii=False)}\n\n"
                    if include_usage and stream_usage is not None:
                        usage_chunk = {
                            "id": resp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": requested_model,
                            "choices": [],
                            "usage": stream_usage,
                        }
                        yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
            finally:
                if tmpdir is not None:
                    tmpdir.cleanup()
                if settings.log_stream_inline:
                    _stream_inline_close(resp_id)
                assembled = _maybe_strip_answer_tags(assembled_text).strip()
                duration_ms = int((time.time() - t0) * 1000)
                
                # Record stats and decrement active count
                _active_requests -= 1
                if stream_failed:
                    _request_stats.record_failure()
                else:
                    _request_stats.record_success(duration_ms, stream_usage)
                _maybe_print_stats()

                suppress_final = settings.log_stream_inline and settings.log_stream_inline_suppress_final
                if suppress_final:
                    _pending_questions.pop(resp_id, None)
                    if not settings.log_render_markdown:
                        usage_str = f" usage={stream_usage}" if isinstance(stream_usage, dict) else ""
                        logger.info(
                            "[%s] response status=200 duration_ms=%d chars=%d%s",
                            resp_id,
                            duration_ms,
                            len(assembled),
                            usage_str,
                        )
                elif log_mode == "qa" and assembled:
                    # Retrieve stored question and print Q+A together
                    stored_q = _pending_questions.pop(resp_id, "")
                    if not _print_qa_together(resp_id, stored_q, assembled, duration_ms=duration_ms, usage=stream_usage):
                        usage_str = f" usage={stream_usage}" if isinstance(stream_usage, dict) else ""
                        logger.info("[%s] response status=200 duration_ms=%d chars=%d%s", resp_id, duration_ms, len(assembled), usage_str)
                        if stored_q:
                            logger.info("[%s] Q:\n%s", resp_id, _truncate_for_log(stored_q))
                        logger.info("[%s] A:\n%s", resp_id, _truncate_for_log(assembled))
                elif log_mode == "full" and assembled:
                    _pending_questions.pop(resp_id, None)  # Clean up
                    if not _maybe_print_markdown(resp_id, "RESPONSE", assembled, duration_ms=duration_ms, usage=stream_usage):
                        usage_str = f" usage={stream_usage}" if isinstance(stream_usage, dict) else ""
                        logger.info("[%s] response status=200 duration_ms=%d chars=%d%s", resp_id, duration_ms, len(assembled), usage_str)
                        logger.info("[%s] RESPONSE:\n%s", resp_id, _truncate_for_log(assembled))
                elif not settings.log_render_markdown:
                    _pending_questions.pop(resp_id, None)  # Clean up
                    usage_str = f" usage={stream_usage}" if isinstance(stream_usage, dict) else ""
                    logger.info("[%s] response status=200 duration_ms=%d chars=%d%s", resp_id, duration_ms, len(assembled), usage_str)

        stream_headers = codex_response_headers if codex_response_headers else None
        return StreamingResponse(sse_gen(), media_type="text/event-stream", headers=stream_headers)
    except (asyncio.TimeoutError, TimeoutError):
        error_msg = f"Request timed out after {settings.timeout_seconds}s"
        logger.error("[%s] error status=504 timeout_seconds=%d", resp_id, settings.timeout_seconds)
        _audit_failed_request(resp_id, request, req, prompt)
        _active_requests -= 1
        _pending_questions.pop(resp_id, None)  # Clean up
        _request_stats.record_failure()
        _print_error_panel(resp_id, error_msg, 504)
        return _openai_error(error_msg, status_code=504)
    except HTTPException:
        # Let FastAPI handle already-structured HTTP errors (auth, validation, etc.).
        _active_requests -= 1
        _pending_questions.pop(resp_id, None)  # Clean up
        _request_stats.record_failure()
        raise
    except Exception as e:
        upstream, error_code, error_headers = _error_meta(e)
        status = upstream or (400 if isinstance(e, RequestInputError) else 500)
        error_msg = str(e)
        logger.error("[%s] error status=%d %s", resp_id, status, _truncate_for_log(error_msg))
        _audit_failed_request(resp_id, request, req, prompt)
        _active_requests -= 1
        _pending_questions.pop(resp_id, None)  # Clean up
        _request_stats.record_failure()
        _print_error_panel(resp_id, error_msg, status)
        return _openai_error(error_msg, status_code=status, code=error_code, headers=error_headers)
