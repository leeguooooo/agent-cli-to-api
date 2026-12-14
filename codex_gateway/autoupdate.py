"""Update a source checkout of the gateway to the newest GitHub release, safely.

Run periodically (see scripts/install_autoupdate.sh). One run:

1. skips if another run holds the lock, or the checkout has local changes;
2. reads the newest release tag from GitHub's /releases/latest redirect (no API quota,
   and never falls back to an unreleased branch);
3. does nothing unless that tag is newer than the running version (never goes back),
   and skips tags that failed before;
4. waits until the gateway has no request in flight (up to --max-idle-wait, then
   updates anyway so a stuck counter can't block updates forever);
5. fast-forwards to the tag, runs `uv sync --frozen`, restarts the launchd service;
6. checks /healthz reports the new version; otherwise rolls back to the previous commit,
   restarts again and records the tag as bad.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "leeguooooo/agent-cli-to-api"
DEFAULT_LABEL = "com.codex-api.gateway"
_TAG_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def log(msg: str) -> None:
    print(f"[autoupdate {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def parse_version(v: str) -> tuple[int, int, int] | None:
    m = _TAG_RE.match((v or "").strip())
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def checkout_version(repo: Path) -> str | None:
    try:
        import tomllib

        with open(repo / "pyproject.toml", "rb") as fh:
            v = tomllib.load(fh).get("project", {}).get("version")
        return v if isinstance(v, str) else None
    except Exception:
        return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def latest_release_tag(repo_slug: str, *, timeout: float = 20.0) -> str | None:
    """Tag of the release GitHub marks as latest, from the /releases/latest redirect."""
    url = f"https://github.com/{repo_slug}/releases/latest"
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "agent-cli-to-api-autoupdate"})
    try:
        opener.open(req, timeout=timeout)
        return None
    except urllib.error.HTTPError as e:
        location = e.headers.get("Location") or ""
    except Exception as e:
        log(f"cannot reach GitHub: {e}")
        return None
    m = re.search(r"/releases/tag/([^/?#]+)$", location)
    return m.group(1) if m else None


def gateway_health(url: str, *, timeout: float = 3.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def git(repo: Path, *args: str, check: bool = True) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip() or out.stdout.strip()}")
    return out.stdout.strip()


def find_uv() -> str | None:
    import shutil

    found = shutil.which("uv")
    if found:
        return found
    for p in (Path.home() / ".local/bin/uv", Path("/opt/homebrew/bin/uv"), Path("/usr/local/bin/uv")):
        if p.exists():
            return str(p)
    return None


def uv_sync(repo: Path) -> bool:
    uv = find_uv()
    if not uv:
        log("uv not found; skipping uv sync")
        return True
    out = subprocess.run([uv, "sync", "--frozen"], cwd=str(repo), capture_output=True, text=True)
    if out.returncode != 0:
        log(f"uv sync --frozen failed: {(out.stderr or out.stdout).strip()[-500:]}")
        return False
    return True


def restart_service(label: str) -> bool:
    out = subprocess.run(
        ["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/{label}"], capture_output=True, text=True
    )
    if out.returncode != 0:
        log(f"launchctl kickstart failed: {(out.stderr or out.stdout).strip()}")
        return False
    return True


@dataclass
class Hooks:
    """Side effects, replaceable in tests."""

    latest_tag: Callable[[], str | None]
    health: Callable[[], dict | None]
    sync: Callable[[Path], bool]
    restart: Callable[[], bool]
    sleep: Callable[[float], None] = time.sleep


def wait_until_idle(hooks: Hooks, *, max_wait: float, poll: float = 10.0, quiet_for: float = 10.0) -> bool:
    """True once no request has been in flight for `quiet_for` seconds (or the gateway is down)."""
    waited = 0.0
    idle_since: float | None = None
    while waited <= max_wait:
        h = hooks.health()
        active = h.get("active_requests") if isinstance(h, dict) else None
        if h is None or not isinstance(active, int):
            return True  # down, or an old build that doesn't report it
        if active == 0:
            idle_since = waited if idle_since is None else idle_since
            if waited - idle_since >= quiet_for:
                return True
        else:
            idle_since = None
        hooks.sleep(poll)
        waited += poll
    return False


def wait_for_version(hooks: Hooks, version: str, *, timeout: float = 90.0, poll: float = 2.0) -> bool:
    waited = 0.0
    while waited <= timeout:
        h = hooks.health()
        if isinstance(h, dict) and h.get("ok") and h.get("version") == version:
            return True
        hooks.sleep(poll)
        waited += poll
    return False


def run_update(
    repo: Path,
    hooks: Hooks,
    *,
    state_dir: Path,
    max_idle_wait: float = 3600.0,
    dry_run: bool = False,
) -> str:
    """Returns a short status word; logs what happened."""
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        log("local changes in the checkout; not updating")
        return "dirty"

    current = checkout_version(repo)
    tag = hooks.latest_tag()
    if not tag or not parse_version(tag):
        log(f"could not determine the latest release (got {tag!r}); not updating")
        return "no-release"
    if not current or not parse_version(current):
        log(f"unknown current version {current!r}; not updating")
        return "unknown-current"
    if parse_version(tag) <= parse_version(current):
        log(f"up to date ({current}; latest release {tag})")
        return "up-to-date"

    bad_file = state_dir / "autoupdate-bad-versions"
    bad = set(bad_file.read_text().split()) if bad_file.exists() else set()
    if tag in bad:
        log(f"{tag} failed before; skipping it (remove it from {bad_file} to retry)")
        return "known-bad"

    git(repo, "fetch", "--tags", "--quiet", "origin")
    target = git(repo, "rev-parse", f"{tag}^{{commit}}")
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    old = git(repo, "rev-parse", "HEAD")
    if branch != "HEAD" and subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", "HEAD", target]
    ).returncode != 0:
        log(f"{tag} is not a fast-forward of {branch}; not updating")
        return "not-ff"

    if dry_run:
        log(f"would update {current} -> {tag}")
        return "dry-run"

    if not wait_until_idle(hooks, max_wait=max_idle_wait):
        # Don't let a stuck counter block updates forever; in-flight requests still get
        # uvicorn's graceful-shutdown window.
        log(f"gateway still busy after {int(max_idle_wait)}s; updating anyway")

    log(f"updating {current} -> {tag} ({old[:7]} -> {target[:7]})")
    if branch != "HEAD":
        git(repo, "merge", "--ff-only", "--quiet", target)
    else:
        git(repo, "checkout", "--quiet", "--detach", target)

    new_version = checkout_version(repo) or tag.lstrip("v")
    synced = hooks.sync(repo)
    restarted = synced and hooks.restart()
    if restarted and wait_for_version(hooks, new_version):
        log(f"updated to {tag}; /healthz reports {new_version}")
        return "updated"

    if not synced:
        log(f"dependency sync for {tag} failed; rolling back to {old[:7]}")
    elif not restarted:
        log(f"restarting the service on {tag} failed; rolling back to {old[:7]}")
    else:
        log(f"{tag} did not come up healthy; rolling back to {old[:7]}")
    if branch != "HEAD":
        git(repo, "reset", "--hard", "--quiet", old)
    else:
        git(repo, "checkout", "--quiet", "--detach", old)
    hooks.sync(repo)
    hooks.restart()
    ok = wait_for_version(hooks, current)
    # Only blame the release when everything else worked and the old version came back
    # fine; sync / restart / machine problems are retried on the next run.
    if restarted and ok:
        state_dir.mkdir(parents=True, exist_ok=True)
        with open(bad_file, "a") as fh:
            fh.write(tag + "\n")
        log(f"rolled back; gateway healthy; {tag} recorded as bad")
    elif ok:
        log("rolled back; gateway healthy; will retry next run")
    else:
        log("rolled back, but the gateway is still not healthy; will retry next run")
    return "rolled-back"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo-dir", default=str(ROOT))
    p.add_argument("--repo", default=os.environ.get("AGENT_CLI_TO_API_REPO", DEFAULT_REPO))
    p.add_argument("--label", default=DEFAULT_LABEL, help="launchd label of the gateway service")
    p.add_argument("--health-url", default="http://127.0.0.1:8000/healthz")
    p.add_argument("--max-idle-wait", type=float, default=3600.0)
    p.add_argument("--state-dir", default=str(Path.home() / ".cache" / "agent-cli-to-api"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(str(state_dir / "autoupdate.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another update is running")
        return 0

    hooks = Hooks(
        latest_tag=lambda: latest_release_tag(args.repo),
        health=lambda: gateway_health(args.health_url),
        sync=uv_sync,
        restart=lambda: restart_service(args.label),
    )
    try:
        status = run_update(
            Path(args.repo_dir), hooks, state_dir=state_dir, max_idle_wait=args.max_idle_wait, dry_run=args.dry_run
        )
    except Exception as e:
        log(f"update failed: {e}")
        return 1
    return 0 if status != "rolled-back" else 1


if __name__ == "__main__":
    sys.exit(main())
