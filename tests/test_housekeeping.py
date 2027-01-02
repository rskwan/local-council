#!/usr/bin/env python3
"""Housekeeping tests: clean-HOME install, SKILL.md flag parity, fake-CLI
adapter contracts (read-only workspace & --no-trace), OpenRouter ZDR fail-closed,
and helper scripts (check_private.py, save_run.py).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
SKILL_MD = REPO_ROOT / "skills" / "council" / "SKILL.md"
INSTALL_SH = REPO_ROOT / "install.sh"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import council  # noqa: E402


def _make_fake_cli(bin_dir: Path, name: str, script_body: str) -> Path:
    path = bin_dir / name
    path.write_text("#!/usr/bin/env python3\n" + script_body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class InstallSmokeTests(unittest.TestCase):
    def test_clean_home_install_and_skill_helpers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="council-home-") as td:
            fake_home = Path(td)
            env = os.environ.copy()
            env["HOME"] = str(fake_home)
            proc = subprocess.run(
                ["bash", str(INSTALL_SH), "--all"],
                env=env,
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

            council_bin = fake_home / ".local" / "bin" / "council"
            council_ui_bin = fake_home / ".local" / "bin" / "council-ui"
            agy_skill = fake_home / ".gemini" / "config" / "skills" / "council"
            claude_skill = fake_home / ".claude" / "skills" / "council"

            for p in (
                council_bin,
                council_ui_bin,
                agy_skill / "SKILL.md",
                agy_skill / "scripts",
                claude_skill / "SKILL.md",
                claude_skill / "scripts",
            ):
                self.assertTrue(p.is_symlink(), f"expected symlink at {p}")
                self.assertTrue(p.exists(), f"broken symlink at {p}")

            # Verify installed CLI runs
            help_proc = subprocess.run(
                [str(council_bin), "--help"],
                env=env,
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
            self.assertIn("--save-local", help_proc.stdout)

            # Verify skill-relative helper paths work from both installed skill directories
            sample = fake_home / "clean.txt"
            sample.write_text("Nothing identifying here.\n", encoding="utf-8")
            for skill_dir in (agy_skill, claude_skill):
                chk = subprocess.run(
                    [sys.executable, "-I", "./scripts/check_private.py", str(sample)],
                    cwd=str(skill_dir),
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(chk.returncode, 0, chk.stderr + chk.stdout)


class SkillFlagParityTests(unittest.TestCase):
    def test_all_flags_in_skill_md_exist_on_cli_parser(self) -> None:
        text = SKILL_MD.read_text(encoding="utf-8")
        ap = council.build_parser({})
        known_flags: set[str] = set()
        for action in ap._actions:  # noqa: SLF001
            known_flags.update(action.option_strings)

        # Match CLI long flags like `--peer-review`, skipping placeholders like `--<alias>-model`
        found_flags = set(re.findall(r"(?<![A-Za-z0-9-])--[a-z][a-z0-9-]+", text))
        # Exclude HTML comments / markdown dividers if any
        missing = sorted(f for f in found_flags if f not in known_flags)
        self.assertEqual(
            missing,
            [],
            f"SKILL.md mentions CLI flag(s) not registered on council.py parser: {missing}",
        )


class FakeCLIAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="council-fake-cli-")
        self.tmp = Path(self._td.name)
        self.bin_dir = self.tmp / "bin"
        self.bin_dir.mkdir()
        self.log_path = self.tmp / "invocations.jsonl"
        self.work_dir = self.tmp / "repo"
        self.work_dir.mkdir()

    def tearDown(self) -> None:
        self._td.cleanup()

    def _read_invocations(self) -> list[dict[str, object]]:
        if not self.log_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_claude_readonly_workspace_and_no_trace_contract(self) -> None:
        _make_fake_cli(
            self.bin_dir,
            "claude",
            f"""
import json, os, sys
rec = {{
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "stdin": sys.stdin.read(),
    "env": {{k: os.environ.get(k) for k in (
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
        "DISABLE_TELEMETRY",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        "DISABLE_ERROR_REPORTING",
    )}},
}}
with open({str(self.log_path)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec) + "\\n")
print("fake claude response")
""",
        )
        with mock.patch.object(council, "find_bin", return_value=str(self.bin_dir / "claude")):
            # General Q&A: no tools allowed
            out = council.run_claude("hello", self.tmp, workspace=False, web=False, no_trace=False)
            self.assertEqual(out, "fake claude response")

            # Read-only workspace + no-trace
            out2 = council.run_claude("inspect", self.work_dir, workspace=True, web=False, no_trace=True)
            self.assertEqual(out2, "fake claude response")

        calls = self._read_invocations()
        self.assertEqual(len(calls), 2)

        qa_argv = calls[0]["argv"]
        assert isinstance(qa_argv, list)
        self.assertIn("--safe-mode", qa_argv)
        self.assertIn("--restricted", qa_argv)
        self.assertIn("--no-session-persistence", qa_argv)
        self.assertEqual(qa_argv[qa_argv.index("--tools") + 1], "")
        self.assertNotIn("--allowedTools", qa_argv)
        self.assertEqual(calls[0]["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")
        self.assertIsNone(calls[0]["env"]["DISABLE_TELEMETRY"])

        ws_argv = calls[1]["argv"]
        assert isinstance(ws_argv, list)
        self.assertEqual(ws_argv[ws_argv.index("--tools") + 1], "Read,Glob,Grep")
        self.assertEqual(ws_argv[ws_argv.index("--allowedTools") + 1], "Read,Glob,Grep")
        self.assertNotIn("Write", ws_argv[ws_argv.index("--tools") + 1])
        self.assertNotIn("Edit", ws_argv[ws_argv.index("--tools") + 1])
        self.assertNotIn("Bash", ws_argv[ws_argv.index("--tools") + 1])
        self.assertEqual(calls[1]["env"]["DISABLE_TELEMETRY"], "1")
        self.assertEqual(calls[1]["env"]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"], "1")
        self.assertEqual(calls[1]["env"]["DISABLE_ERROR_REPORTING"], "1")

    def test_codex_readonly_workspace_and_no_trace_contract(self) -> None:
        _make_fake_cli(
            self.bin_dir,
            "codex",
            f"""
import json, os, sys
from pathlib import Path
argv = sys.argv[1:]
rec = {{"argv": argv, "cwd": os.getcwd(), "stdin": sys.stdin.read()}}
with open({str(self.log_path)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec) + "\\n")
if "-o" in argv:
    out_file = Path(argv[argv.index("-o") + 1])
    out_file.write_text("fake codex response\\n", encoding="utf-8")
""",
        )
        with mock.patch.object(council, "find_bin", return_value=str(self.bin_dir / "codex")):
            out = council.run_codex("check repo", self.work_dir, workspace=True, web=False, no_trace=True)
            self.assertEqual(out, "fake codex response")

        calls = self._read_invocations()
        self.assertEqual(len(calls), 1)
        argv = calls[0]["argv"]
        assert isinstance(argv, list)
        self.assertEqual(argv[argv.index("--sandbox") + 1], "read-only")
        self.assertIn("--ephemeral", argv)
        self.assertIn("--no-read-memories", argv)
        self.assertIn("--ignore-user-config", argv)
        self.assertIn("--ignore-rules", argv)
        self.assertEqual(argv[argv.index("--web-search") + 1], "disabled")
        self.assertIn("analytics.enabled=false", argv)
        self.assertIn('history.persistence="none"', argv)

    def test_agy_plan_sandbox_and_no_trace_cleanup(self) -> None:
        _make_fake_cli(
            self.bin_dir,
            "agy",
            f"""
import json, os, sys
argv = sys.argv[1:]
rec = {{"argv": argv, "cwd": os.getcwd()}}
with open({str(self.log_path)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec) + "\\n")
if argv[:2] == ["conversations", "clean"]:
    print("cleaned")
else:
    print(json.dumps({{"conversation_id": "conv-test-123", "response": "fake agy response"}}))
""",
        )
        with mock.patch.object(council, "find_bin", return_value=str(self.bin_dir / "agy")):
            out = council.run_agy("question", self.work_dir, workspace=True, no_trace=True)
            self.assertEqual(out, "fake agy response")

        calls = self._read_invocations()
        self.assertEqual(len(calls), 2)
        run_argv = calls[0]["argv"]
        clean_argv = calls[1]["argv"]
        assert isinstance(run_argv, list) and isinstance(clean_argv, list)
        self.assertEqual(run_argv[run_argv.index("--mode") + 1], "plan")
        self.assertIn("--sandbox", run_argv)
        self.assertEqual(run_argv[run_argv.index("--output-format") + 1], "json")
        self.assertEqual(clean_argv, ["conversations", "clean", "--yes", "conv-test-123"])


class PrivacyAndHelpersTests(unittest.TestCase):
    def test_openrouter_no_trace_enforces_zdr_and_fails_closed_on_404(self) -> None:
        captured: dict[str, object] = {}

        def fake_post(api_key: str, body: dict[str, object], timeout: int) -> dict[str, object]:
            captured["body"] = body
            raise urllib.error.HTTPError(
                council.OPENROUTER_API_URL,
                404,
                "Not Found",
                {},
                io.BytesIO(b'{"error":"No endpoints found"}'),
            )

        with mock.patch.object(council, "_post_openrouter", side_effect=fake_post):
            with self.assertRaises(RuntimeError) as ctx:
                council.run_openrouter(
                    "secret",
                    model_slug="qwen/qwen4-max",
                    no_trace=True,
                    api_key="sk-or-test",
                )

        self.assertEqual(
            captured["body"]["provider"],
            {"data_collection": "deny", "zdr": True, "allow_fallbacks": False},
        )
        self.assertIn("no ZDR", str(ctx.exception))

    def test_no_save_and_save_local_are_mutually_exclusive(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            council.main(["--no-save", "--save-local", "hello"])
        self.assertIn("cannot be used together", str(ctx.exception))

    def test_check_private_flags_patterns_and_custom_terms(self) -> None:
        with tempfile.TemporaryDirectory(prefix="council-priv-") as td:
            fake_home = Path(td)
            cfg_dir = fake_home / ".config" / "council"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "private-terms.txt").write_text("# comment\nAcmeSecret\n", encoding="utf-8")

            dirty = fake_home / "dirty.md"
            dirty.write_text("Contact alice@example.com about AcmeSecret (#42, $500).\n", encoding="utf-8")
            clean = fake_home / "clean.md"
            clean.write_text("General architecture question about queues.\n", encoding="utf-8")

            env = os.environ.copy()
            env["HOME"] = str(fake_home)

            p_dirty = subprocess.run(
                [sys.executable, "-I", str(SCRIPTS_DIR / "check_private.py"), str(dirty)],
                env=env,
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(p_dirty.returncode, 1)
            self.assertIn("email: alice@example.com", p_dirty.stdout)
            self.assertIn("private term: AcmeSecret", p_dirty.stdout)
            self.assertIn("issue or PR number: #42", p_dirty.stdout)
            self.assertIn("dollar amount: $500", p_dirty.stdout)

            p_clean = subprocess.run(
                [sys.executable, "-I", str(SCRIPTS_DIR / "check_private.py"), str(clean)],
                env=env,
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(p_clean.returncode, 0, p_clean.stdout + p_clean.stderr)

    def test_save_run_imports_json_and_rejects_unsafe_run_id(self) -> None:
        with tempfile.TemporaryDirectory(prefix="council-save-") as td:
            fake_home = Path(td)
            env = os.environ.copy()
            env["HOME"] = str(fake_home)

            bad_json = fake_home / "bad.json"
            bad_json.write_text(json.dumps({"run_id": "../escape"}), encoding="utf-8")
            p_bad = subprocess.run(
                [sys.executable, "-I", str(SCRIPTS_DIR / "save_run.py"), str(bad_json)],
                env=env,
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertIn("unsafe run id", p_bad.stderr)

            good_payload = {
                "run_id": "2027-01-01_120000-test-run",
                "timestamp": "2027-01-01 12:00:00",
                "question": "Test question",
                "mode": "general Q&A + no-trace",
                "pipeline": "2-stage MoA",
                "synthesizer": "claude",
                "display_names": {"agy": "Gemini (agy)", "claude": "Claude (claude)"},
                "label_map": {"Response A": "agy"},
                "stage1": [
                    {
                        "model": "agy",
                        "display_name": "Gemini (agy)",
                        "label": "Response A",
                        "ok": True,
                        "output": "Answer A",
                        "error": "",
                        "elapsed_sec": 1.2,
                        "cli_model": "default",
                        "cost_usd": None,
                    }
                ],
                "peer_reviews": [],
                "synthesis": {
                    "model": "claude",
                    "display_name": "Claude (claude)",
                    "label": "",
                    "ok": True,
                    "output": "Final synthesis",
                    "error": "",
                    "elapsed_sec": 0.9,
                    "cli_model": "default",
                    "cost_usd": None,
                },
            }
            good_json = fake_home / "good.json"
            good_json.write_text(json.dumps(good_payload), encoding="utf-8")
            p_good = subprocess.run(
                [sys.executable, "-I", str(SCRIPTS_DIR / "save_run.py"), str(good_json)],
                env=env,
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(p_good.returncode, 0, p_good.stderr + p_good.stdout)
            saved_dir = fake_home / ".local" / "share" / "council" / "runs" / "2027-01-01_120000-test-run"
            self.assertTrue((saved_dir / "report.md").exists())
            self.assertTrue((saved_dir / "report.html").exists())
            self.assertTrue((saved_dir / "run.json").exists())


class BlindRevealTests(unittest.TestCase):
    def test_blind_requires_local_save(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            council.main(["--blind", "--no-save", "hello"])
        self.assertIn("--blind requires saving", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            council.main(["--blind", "--no-trace", "hello"])
        self.assertIn("--blind requires saving", str(ctx2.exception))

    def test_blind_hides_identities_in_stdout_and_stderr_then_reveal_unmasks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="council-blind-") as td:
            runs_dir = Path(td) / "runs"
            out_dir = runs_dir / "2027-01-01_120000-blind-check"
            bin_dir = Path(td) / "bin"
            bin_dir.mkdir()

            _make_fake_cli(
                bin_dir,
                "agy",
                "import sys; print('First independent point about caching.')\n",
            )
            _make_fake_cli(
                bin_dir,
                "claude",
                "import sys; text = sys.stdin.read()\n"
                "print('Chairman verdict citing Response A and Response B.' if 'Chairman' in text else 'Second independent point about locks.')\n",
            )

            def fake_find_bin(name: str) -> str | None:
                p = bin_dir / name
                return str(p) if p.exists() else None

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with (
                mock.patch.object(council, "find_bin", side_effect=fake_find_bin),
                mock.patch.object(council, "get_openrouter_key", return_value="sk-or-test"),
                mock.patch.object(council, "run_openrouter", return_value=("Third independent point.", 0.0123)),
                mock.patch.object(council, "DEFAULT_RUNS_DIR", runs_dir),
                mock.patch.object(sys, "stdout", stdout_buf),
                mock.patch.object(sys, "stderr", stderr_buf),
            ):
                council.main([
                    "--blind",
                    "--models", "agy,claude,deepseek",
                    "--synthesizer", "claude",
                    "--seed", "42",
                    "--format", "json",
                    "--out", str(out_dir),
                    "Compare caching vs locks",
                ])

            stdout_text = stdout_buf.getvalue()
            stderr_text = stderr_buf.getvalue()
            for forbidden in ("agy", "claude", "deepseek", "Gemini", "Claude", "DeepSeek", "$", "0.0123"):
                self.assertNotIn(forbidden, stdout_text, f"leaked {forbidden!r} in blind stdout")
                self.assertNotIn(forbidden, stderr_text, f"leaked {forbidden!r} in blind stderr")

            blind_json = json.loads(stdout_text)
            self.assertTrue(blind_json["blind"])
            self.assertEqual(blind_json["label_map"], {})
            self.assertEqual(blind_json["synthesizer"], "chairman")
            self.assertEqual([r["label"] for r in blind_json["stage1"]], ["Response A", "Response B", "Response C"])
            self.assertTrue(all(r["cost_usd"] is None for r in blind_json["stage1"]))
            self.assertEqual(blind_json["synthesis"]["display_name"], "Chairman")
            self.assertIsNone(blind_json["synthesis"]["cost_usd"])
            self.assertNotIn("agy", blind_json["files"])
            self.assertNotIn("claude", blind_json["files"])
            self.assertNotIn("deepseek", blind_json["files"])

            # Saved run.json on disk retains the true mapping for --reveal
            saved_run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(set(saved_run["label_map"].values()), {"agy", "claude", "deepseek"})

            # Now test --reveal in both json and markdown formats
            rev_json_buf = io.StringIO()
            with (
                mock.patch.object(council, "DEFAULT_RUNS_DIR", runs_dir),
                mock.patch.object(sys, "stdout", rev_json_buf),
            ):
                council.main(["--reveal", out_dir.name, "--format", "json"])
            rev_data = json.loads(rev_json_buf.getvalue())
            self.assertEqual(rev_data["label_map"], saved_run["label_map"])
            self.assertEqual(rev_data["synthesizer"], "claude")
            self.assertAlmostEqual(rev_data["total_openrouter_cost_usd"], 0.0123, places=4)

            rev_md_buf = io.StringIO()
            with (
                mock.patch.object(council, "DEFAULT_RUNS_DIR", runs_dir),
                mock.patch.object(sys, "stdout", rev_md_buf),
            ):
                council.main(["--reveal", "latest"])
            rev_md = rev_md_buf.getvalue()
            self.assertIn("Anonymized Key:", rev_md)
            self.assertIn("Gemini (agy)", rev_md)
            self.assertIn("Claude (claude)", rev_md)


if __name__ == "__main__":
    unittest.main()
