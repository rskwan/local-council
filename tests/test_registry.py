#!/usr/bin/env python3
"""Unit tests verifying the shared model/preset/effort registry and CLI/UI parity."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import council  # noqa: E402
import council_ui  # noqa: E402
import registry  # noqa: E402


class RegistryTests(unittest.TestCase):
    def test_registry_loads_and_matches_exports(self) -> None:
        reg = registry.REGISTRY
        self.assertEqual(council.LOCAL_MODELS, reg.local_models)
        self.assertEqual(council.DEFAULT_OR_ALIASES, reg.openrouter_aliases)
        self.assertEqual(council.PRESETS, reg.preset_models)
        self.assertEqual(council.BASE_MODEL_DISPLAY, reg.display_names)
        self.assertGreaterEqual(len(reg.local_models), 1)
        self.assertGreaterEqual(len(reg.openrouter_aliases), 1)
        self.assertGreaterEqual(len(reg.presets), 1)

    def test_cli_and_ui_presets_are_identical(self) -> None:
        with mock.patch.object(council, "load_config", return_value={}):
            ui_payload = council_ui.build_config_payload()
            cli_presets = council.get_presets({})

        ui_presets = ui_payload["presets"]
        assert isinstance(ui_presets, dict)
        ui_named = {k: tuple(v["models"]) for k, v in ui_presets.items() if k != "default"}
        cli_named = {k: spec.models for k, spec in cli_presets.items()}
        self.assertEqual(ui_named, cli_named)

        # Ensure old drifted keys are gone and unified keys exist
        self.assertNotIn("asia", cli_named)
        self.assertNotIn("jp_zdr", ui_named)
        for expected in ("3", "5", "pack", "jp", "jp-zdr", "fast"):
            self.assertIn(expected, cli_named)
            self.assertIn(expected, ui_named)

    def test_cli_parser_generated_from_registry(self) -> None:
        ap = council.build_parser({})
        # Every preset is accepted
        for pid in registry.REGISTRY.preset_models:
            ns = ap.parse_args(["--preset", pid, "hello"])
            self.assertEqual(ns.preset, pid)
        # Every model has a --<id>-model override flag
        for spec in registry.REGISTRY.models:
            flag = f"--{spec.id}-model"
            ns = ap.parse_args([flag, "test/override", "hello"])
            attr = f"{spec.id.replace('-', '_')}_model"
            self.assertEqual(getattr(ns, attr), "test/override")
        # Effort choices match registry
        for eff in registry.REGISTRY.effort_choices:
            ns = ap.parse_args(["--effort", eff, "hello"])
            self.assertEqual(ns.effort, eff)

    def test_ui_payload_models_and_efforts_match_registry(self) -> None:
        with mock.patch.object(council, "load_config", return_value={}):
            payload = council_ui.build_config_payload()
        self.assertEqual(payload["efforts"], list(registry.REGISTRY.ui_effort_choices))
        ui_model_ids = [m["id"] for m in payload["models"]]
        reg_model_ids = [m.id for m in registry.REGISTRY.models]
        self.assertEqual(ui_model_ids, reg_model_ids)
        for m in payload["models"]:
            self.assertIn("meta", m)
            self.assertTrue(m["meta"].get("best_for"), f"missing best_for metadata for {m['id']}")

    def test_ui_html_has_no_hardcoded_model_table_rows(self) -> None:
        self.assertNotIn("Gemini 4 Neon", council_ui.UI_HTML)
        self.assertNotIn("Opus 5.6", council_ui.UI_HTML)
        self.assertNotIn("6.3 Astra", council_ui.UI_HTML)
        self.assertIn('id="guide-models-body"', council_ui.UI_HTML)
        self.assertIn('id="guide-presets"', council_ui.UI_HTML)

    def test_effort_resolution(self) -> None:
        reg = registry.REGISTRY
        self.assertEqual(reg.resolve_effort("codex", "max"), "xhigh")
        self.assertEqual(reg.resolve_effort("codex", "high"), "high")
        self.assertEqual(reg.resolve_effort("deepseek", "max"), "xhigh")
        self.assertEqual(reg.resolve_effort("or:some/model", "max"), "xhigh")
        self.assertEqual(reg.resolve_effort("claude", "high"), "high")
        self.assertIsNone(reg.resolve_effort("codex", None))

    def test_config_and_env_overrides(self) -> None:
        cfg = {
            "aliases": {
                "deepseek": "deepseek/custom-slug",
                "custom-or": "acme/custom-1",
            },
            "presets": {
                "tiny": ["agy", "claude"],
                "team": {
                    "label": "Team Mix",
                    "models": ["agy", "custom-or"],
                    "description": "custom team preset",
                },
            },
        }
        with mock.patch.dict(os.environ, {"COUNCIL_KIMI_MODEL": "moonshotai/kimi-env"}, clear=False):
            aliases = council.get_or_aliases(cfg)
            self.assertEqual(aliases["deepseek"], "deepseek/custom-slug")
            self.assertEqual(aliases["custom-or"], "acme/custom-1")
            self.assertEqual(aliases["kimi"], "moonshotai/kimi-env")

        presets = council.get_presets(cfg)
        self.assertEqual(presets["tiny"].models, ("agy", "claude"))
        self.assertEqual(presets["team"].label, "Team Mix")
        self.assertEqual(presets["team"].models, ("agy", "custom-or"))

        # Custom preset accepted by parser and exposed in UI
        ap = council.build_parser(cfg)
        ns = ap.parse_args(["--preset", "team", "hello"])
        self.assertEqual(ns.preset, "team")

        with mock.patch.object(council, "load_config", return_value=cfg):
            ui_payload = council_ui.build_config_payload()
        self.assertIn("team", ui_payload["presets"])
        self.assertEqual(ui_payload["presets"]["team"]["models"], ["agy", "custom-or"])
        self.assertIn("custom-or", [m["id"] for m in ui_payload["models"]])

    def test_invalid_registry_raises(self) -> None:
        bad = {
            "models": [{"id": "agy", "kind": "local", "display_name": "Gemini"}],
            "presets": [{"id": "3", "label": "3", "models": ["agy", "missing"]}],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "models.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                registry.load_registry(p)

    def test_isolated_python_cli_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-I", str(SCRIPTS_DIR / "council.py"), "--help"],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("jp-zdr", proc.stdout)
        self.assertIn("pack", proc.stdout)


if __name__ == "__main__":
    unittest.main()
