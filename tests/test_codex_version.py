import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from codex_gateway import config


class DetectCodexVersionTests(unittest.TestCase):
    def test_finds_cli_in_local_bin_when_not_on_path(self) -> None:
        # launchd runs the gateway without ~/.local/bin on PATH; a stale
        # ~/.codex/version.json must not win over the installed CLI.
        with tempfile.TemporaryDirectory() as home:
            bin_dir = Path(home) / ".local" / "bin"
            bin_dir.mkdir(parents=True)
            codex = bin_dir / "codex"
            codex.write_text("#!/bin/sh\necho codex-cli 9.8.7\n")
            codex.chmod(0o755)
            (Path(home) / ".codex").mkdir()
            (Path(home) / ".codex" / "version.json").write_text('{"latest_version": "0.1.0"}')
            with mock.patch.object(config.shutil, "which", return_value=None), mock.patch.object(
                config.Path, "home", return_value=Path(home)
            ):
                self.assertEqual(config._detect_codex_cli_version(), "9.8.7")


    def test_takes_newest_version_across_sources(self) -> None:
        # No CLI found; the models cache was fetched by a newer client than version.json says.
        with tempfile.TemporaryDirectory() as home:
            codex_home = Path(home) / ".codex"
            codex_home.mkdir()
            (codex_home / "version.json").write_text('{"latest_version": "0.174.0"}')
            (codex_home / "models_cache.json").write_text('{"client_version": "0.180.2", "models": []}')
            with mock.patch.object(config.shutil, "which", return_value=None), mock.patch.object(
                config.Path, "home", return_value=Path(home)
            ), mock.patch.dict(os.environ, {"CODEX_BIN": ""}):
                self.assertEqual(config._detect_codex_cli_version(), "0.180.2")

    def test_floor_when_nothing_found(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            with mock.patch.object(config.shutil, "which", return_value=None), mock.patch.object(
                config.Path, "home", return_value=Path(home)
            ):
                self.assertEqual(config._detect_codex_cli_version(), config._FALLBACK_CODEX_VERSION)

    def test_resolve_bin_checks_user_bin_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            bun = Path(home) / ".bun" / "bin"
            bun.mkdir(parents=True)
            tool = bun / "gemini"
            tool.write_text("#!/bin/sh\n")
            tool.chmod(0o755)
            with mock.patch.object(config.shutil, "which", return_value=None), mock.patch.object(
                config.Path, "home", return_value=Path(home)
            ):
                self.assertEqual(config.resolve_bin("gemini"), str(tool))
                self.assertIsNone(config.resolve_bin("no-such-tool"))


if __name__ == "__main__":
    unittest.main()
