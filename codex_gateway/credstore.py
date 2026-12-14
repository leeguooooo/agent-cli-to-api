"""Safe handling of credential files that hold rotating OAuth refresh tokens.

A refresh token is single-use: once a refresh succeeds, the old refresh token is spent.
Two refreshes racing with the same token (two requests in this process, the doctor
command, a second gateway) end with one of them getting `refresh_token_reused` and the
account signed out. So every refresh:

1. takes an in-process asyncio lock and a cross-process file lock (`<file>.lock`),
2. re-reads the file under the lock and skips the refresh if someone already did it,
3. runs shielded from request cancellation (a spent token must be saved),
4. writes atomically (temp file + rename, mode 0600), keeping fields it doesn't know,
5. never writes back after a failed parse (a half-written file is not "empty").
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
from collections.abc import AsyncIterator, Awaitable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypeVar

T = TypeVar("T")

_locks: dict[str, asyncio.Lock] = {}


def secure_write_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomic replace with 0600 permissions (tokens may be present)."""
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False) as f:
        tmp = Path(f.name)
        try:
            os.chmod(tmp, 0o600)
        except Exception:
            pass
        f.write(data)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass


class CredentialFileUnreadable(Exception):
    """The credential file exists but could not be parsed (possibly mid-write)."""


def read_json_object(path: Path) -> dict[str, Any] | None:
    """The file's JSON object; None if missing. Raises CredentialFileUnreadable on bad JSON."""
    try:
        text = path.expanduser().read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        obj = json.loads(text)
    except Exception as e:
        raise CredentialFileUnreadable(str(path)) from e
    if not isinstance(obj, dict):
        raise CredentialFileUnreadable(str(path))
    return obj


def _flock(lock_path: Path) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _funlock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextlib.asynccontextmanager
async def credential_lock(path: Path) -> AsyncIterator[None]:
    """Serialize refreshes of one credential file, in this process and across processes."""
    key = str(path.expanduser().resolve())
    lock = _locks.setdefault(key, asyncio.Lock())
    async with lock:
        fd = await asyncio.to_thread(_flock, Path(key + ".lock"))
        try:
            yield
        finally:
            _funlock(fd)


async def run_shielded(coro: Awaitable[T]) -> T:
    """Finish `coro` even if the request that awaits it is cancelled (client hung up)."""
    task = asyncio.ensure_future(coro)
    return await asyncio.shield(task)
