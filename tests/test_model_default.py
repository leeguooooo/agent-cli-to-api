import dataclasses
import unittest
from unittest import mock

from codex_gateway import codex_models, server


class UnknownModelToDefaultTests(unittest.TestCase):
    def setUp(self):
        meta = codex_models.ModelMeta(instructions=None, efforts=("low",), default_effort="low")
        p = mock.patch.object(codex_models, "_live_meta", {"gpt-6.3-astra": meta, "gpt-5.6-sol": meta})
        p.start()
        self.addCleanup(p.stop)

    def _with(self, fallback):
        return mock.patch.object(server, "settings", dataclasses.replace(server.settings, codex_model_fallback=fallback))

    def test_unlisted_model_becomes_default(self):
        with self._with(True):
            self.assertIsNone(server._codex_model_or_default("gpt-5.5"))
            self.assertIsNone(server._codex_model_or_default("claude-sonnet-4"))

    def test_listed_model_kept(self):
        with self._with(True):
            self.assertEqual(server._codex_model_or_default("gpt-5.6-sol"), "gpt-5.6-sol")

    def test_off_keeps_model(self):
        with self._with(False):
            self.assertEqual(server._codex_model_or_default("gpt-5.5"), "gpt-5.5")

    def test_unknown_list_keeps_model(self):
        with self._with(True), mock.patch.object(codex_models, "_live_meta", {}), \
                mock.patch.object(codex_models, "_file_meta", {}), \
                mock.patch.object(codex_models, "available_codex_models", lambda home: []):
            self.assertEqual(server._codex_model_or_default("gpt-5.5"), "gpt-5.5")

    def test_default_is_on(self):
        self.assertTrue(server.settings.codex_model_fallback)


if __name__ == "__main__":
    unittest.main()
