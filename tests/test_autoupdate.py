import subprocess
import tempfile
import unittest
from pathlib import Path

from codex_gateway import autoupdate
from codex_gateway.autoupdate import Hooks, run_update


def sh(cwd, *args):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


def commit_version(repo: Path, version: str, tag: bool = True) -> None:
    (repo / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{version}"\n')
    sh(repo, "git", "add", "pyproject.toml")
    sh(repo, "git", "commit", "-q", "-m", f"v{version}")
    if tag:
        sh(repo, "git", "tag", f"v{version}")


class FakeGateway:
    """Health endpoint whose version follows the checkout after each restart."""

    def __init__(self, repo: Path, *, broken_versions=(), active=None):
        self.repo = repo
        self.broken = set(broken_versions)
        self.version = autoupdate.checkout_version(repo)
        self.active = list(active or [])
        self.restarts = 0
        self.syncs = 0

    def health(self):
        active = self.active.pop(0) if self.active else 0
        if self.version in self.broken:
            return None
        return {"ok": True, "version": self.version, "active_requests": active}

    def restart(self):
        self.restarts += 1
        self.version = autoupdate.checkout_version(self.repo)
        return True

    def sync(self, repo):
        self.syncs += 1
        return True


class AutoUpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.origin = base / "origin"
        self.origin.mkdir()
        sh(self.origin, "git", "init", "-q", "-b", "main")
        sh(self.origin, "git", "config", "user.email", "t@example.com")
        sh(self.origin, "git", "config", "user.name", "t")
        commit_version(self.origin, "0.2.7")
        self.repo = base / "checkout"
        sh(base, "git", "clone", "-q", str(self.origin), str(self.repo))
        self.state = base / "state"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def hooks(self, gw: FakeGateway, tag: str | None) -> Hooks:
        return Hooks(latest_tag=lambda: tag, health=gw.health, sync=gw.sync, restart=gw.restart, sleep=lambda s: None)

    def run_it(self, gw, tag, **kw):
        return run_update(self.repo, self.hooks(gw, tag), state_dir=self.state, **kw)

    def test_updates_to_newer_release_and_checks_health(self) -> None:
        commit_version(self.origin, "0.2.8")
        gw = FakeGateway(self.repo)
        self.assertEqual(self.run_it(gw, "v0.2.8"), "updated")
        self.assertEqual(autoupdate.checkout_version(self.repo), "0.2.8")
        self.assertEqual(gw.restarts, 1)
        self.assertEqual(gw.syncs, 1)

    def test_never_goes_back_or_sideways(self) -> None:
        gw = FakeGateway(self.repo)
        self.assertEqual(self.run_it(gw, "v0.2.6"), "up-to-date")
        self.assertEqual(self.run_it(gw, "v0.2.7"), "up-to-date")
        self.assertEqual(gw.restarts, 0)

    def test_no_release_info_means_no_update(self) -> None:
        commit_version(self.origin, "0.2.8")
        gw = FakeGateway(self.repo)
        self.assertEqual(self.run_it(gw, None), "no-release")
        self.assertEqual(autoupdate.checkout_version(self.repo), "0.2.7")

    def test_local_changes_block_the_update(self) -> None:
        commit_version(self.origin, "0.2.8")
        (self.repo / "pyproject.toml").write_text("edited")
        gw = FakeGateway(self.repo)
        self.assertEqual(self.run_it(gw, "v0.2.8"), "dirty")

    def test_unhealthy_release_is_rolled_back_and_remembered(self) -> None:
        commit_version(self.origin, "0.2.8")
        gw = FakeGateway(self.repo, broken_versions={"0.2.8"})
        self.assertEqual(self.run_it(gw, "v0.2.8"), "rolled-back")
        self.assertEqual(autoupdate.checkout_version(self.repo), "0.2.7")
        self.assertEqual(gw.restarts, 2)
        # The bad tag is not retried.
        self.assertEqual(self.run_it(gw, "v0.2.8"), "known-bad")
        self.assertEqual(gw.restarts, 2)

    def test_failed_sync_is_rolled_back_but_not_blacklisted(self) -> None:
        commit_version(self.origin, "0.2.8")
        gw = FakeGateway(self.repo)
        results = iter([False, True])
        gw.sync = lambda repo: next(results)
        self.assertEqual(self.run_it(gw, "v0.2.8"), "rolled-back")
        self.assertEqual(autoupdate.checkout_version(self.repo), "0.2.7")
        self.assertFalse((self.state / "autoupdate-bad-versions").exists())
        gw.sync = lambda repo: True
        self.assertEqual(self.run_it(gw, "v0.2.8"), "updated")

    def test_waits_for_idle_before_restarting(self) -> None:
        commit_version(self.origin, "0.2.8")
        gw = FakeGateway(self.repo, active=[2, 1, 0, 0, 0])
        self.assertEqual(self.run_it(gw, "v0.2.8"), "updated")
        self.assertEqual(gw.active, [])  # it polled through the busy period

    def test_not_fast_forward_is_left_alone(self) -> None:
        commit_version(self.origin, "0.2.8")
        (self.repo / "local.txt").write_text("x")
        sh(self.repo, "git", "add", "local.txt")
        sh(self.repo, "git", "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "local")
        gw = FakeGateway(self.repo)
        self.assertEqual(self.run_it(gw, "v0.2.8"), "not-ff")

    def test_detached_checkout_follows_tags(self) -> None:
        sh(self.repo, "git", "checkout", "-q", "--detach", "v0.2.7")
        commit_version(self.origin, "0.2.8")
        gw = FakeGateway(self.repo)
        self.assertEqual(self.run_it(gw, "v0.2.8"), "updated")
        self.assertEqual(autoupdate.checkout_version(self.repo), "0.2.8")


class ParseTests(unittest.TestCase):
    def test_versions(self) -> None:
        self.assertEqual(autoupdate.parse_version("v0.2.10"), (0, 2, 10))
        self.assertGreater(autoupdate.parse_version("v0.2.10"), autoupdate.parse_version("0.2.9"))
        self.assertIsNone(autoupdate.parse_version("v0.2.8-3-gabc"))


if __name__ == "__main__":
    unittest.main()
