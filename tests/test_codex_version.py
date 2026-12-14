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


if __name__ == "__main__":
    unittest.main()
