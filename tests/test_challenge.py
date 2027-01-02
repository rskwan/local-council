#!/usr/bin/env python3
"""Unit tests for Challenge mode (`--mode challenge`, `--resolve`, `--verdicts`)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import challenge  # noqa: E402
import council  # noqa: E402


def _make_fake_cli(bin_dir: Path, name: str, script_body: str) -> Path:
    path = bin_dir / name
    path.write_text("#!/usr/bin/env python3\n" + script_body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class ChallengeParserTests(unittest.TestCase):
    def test_parses_fenced_json_and_verifies_quotes(self) -> None:
        corpus = "Plan: drop column user_id in migration 004.\nNote: billing.py still reads user_id."
        raw = """```json
{
  "objections": [
    {
      "claim": "Dropping user_id breaks billing",
      "failure_scenario": "billing.py crashes on read after migration 004 runs",
      "evidence": [
        {"source": "plan.md", "quote": "billing.py still reads user_id"},
        {"source": "plan.md", "quote": "nonexistent fabricated quote"}
      ],
      "check": "Grep for user_id in billing.py"
    }
  ],
  "context_requests": ["Show migration 004 rollback script"]
}
```"""
        objs, reqs = challenge.parse_challenge_response(raw, corpus=corpus)
        self.assertEqual(len(objs), 1)
        self.assertEqual(len(reqs), 1)
        self.assertTrue(objs[0]["evidence"][0]["quote_found"])
        self.assertFalse(objs[0]["evidence"][1]["quote_found"])

    def test_zero_objections_is_valid_and_limits_enforced(self) -> None:
        objs, reqs = challenge.parse_challenge_response('{"objections": [], "context_requests": []}', corpus="text")
        self.assertEqual(objs, [])
        self.assertEqual(reqs, [])

        many = {
            "objections": [
                {"claim": f"c{i}", "failure_scenario": f"f{i}", "evidence": [], "check": ""}
                for i in range(6)
            ],
            "context_requests": ["r1", "r2", "r3", "r4"],
        }
        objs2, reqs2 = challenge.parse_challenge_response(json.dumps(many), corpus="text")
        self.assertEqual(len(objs2), challenge.MAX_OBJECTIONS_PER_MODEL)
        self.assertEqual(len(reqs2), challenge.MAX_CONTEXT_REQUESTS_PER_MODEL)

        # Custom max_objections (e.g. 9-objection arm) and omission kind
        objs3, _ = challenge.parse_challenge_response(json.dumps(many), corpus="text", max_objections=5)
        self.assertEqual(len(objs3), 5)

        omission_raw = json.dumps({
            "objections": [{
                "kind": "omission",
                "claim": "No rollback step defined",
                "failure_scenario": "Failed migration cannot be reversed",
                "evidence": [],
                "check": "Check plan for rollback instructions",
            }],
            "context_requests": [],
        })
        objs4, _ = challenge.parse_challenge_response(omission_raw, corpus="text")
        self.assertEqual(objs4[0]["kind"], "omission")
        md = challenge.render_challenge_markdown({"status": "complete", "packet_sha256": "abc", "objections": [{"id": "O1", "raised_by_label": "Response A", "raised_by_display": "Claude", **objs4[0]}]})
        self.assertIn("omission — missing from packet", md)

    def test_invalid_schema_raises(self) -> None:
        with self.assertRaises(ValueError):
            challenge.parse_challenge_response("Just prose, no JSON at all.", corpus="text")
        with self.assertRaises(ValueError):
            challenge.parse_challenge_response('{"objections": [{"claim": "only claim"}]}', corpus="text")


class ChallengeEndToEndTests(unittest.TestCase):
    def test_challenge_mode_blind_partial_resolve_and_reveal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="council-challenge-") as td:
            runs_dir = Path(td) / "runs"
            out_dir = runs_dir / "2027-01-01_120000-plan-challenge"
            bin_dir = Path(td) / "bin"
            bin_dir.mkdir()

            plan_file = Path(td) / "plan.md"
            plan_file.write_text("Step 1: Delete old_table before backfilling new_table.\n", encoding="utf-8")

            # agy returns valid JSON with 1 objection
            _make_fake_cli(
                bin_dir,
                "agy",
                """
import json
print(json.dumps({
    "objections": [{
        "claim": "Deleting old_table before backfill causes data loss",
        "failure_scenario": "new_table has no source rows to copy from",
        "evidence": [{"source": "plan.md", "quote": "Delete old_table before backfilling new_table"}],
        "check": "Check step ordering in plan.md"
    }],
    "context_requests": ["Include backup retention policy"]
}))
""",
            )
            # claude returns invalid prose -> should mark run partial, NOT "no objections"
            _make_fake_cli(
                bin_dir,
                "claude",
                "print('Looks mostly fine, here is an essay instead of JSON.')\n",
            )

            def fake_find_bin(name: str) -> str | None:
                p = bin_dir / name
                return str(p) if p.exists() else None

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with (
                mock.patch.object(council, "find_bin", side_effect=fake_find_bin),
                mock.patch.object(council, "DEFAULT_RUNS_DIR", runs_dir),
                mock.patch.object(sys, "stdout", stdout_buf),
                mock.patch.object(sys, "stderr", stderr_buf),
            ):
                council.main([
                    "--mode", "challenge",
                    "--blind",
                    "--models", "agy,claude",
                    "--seed", "7",
                    "--format", "json",
                    "-c", str(plan_file),
                    "--out", str(out_dir),
                    "Challenge this migration plan",
                ])

            stdout_text = stdout_buf.getvalue()
            stderr_text = stderr_buf.getvalue()
            for forbidden in ("agy", "claude", "Gemini", "Claude"):
                self.assertNotIn(forbidden, stdout_text)
                self.assertNotIn(forbidden, stderr_text)

            blind_out = json.loads(stdout_text)
            self.assertEqual(blind_out["synthesizer"], "none")
            self.assertIsNone(blind_out["synthesis"])
            ledger = blind_out["challenge_ledger"]
            self.assertEqual(ledger["status"], "partial")
            self.assertEqual(len(ledger["objections"]), 1)
            self.assertEqual(ledger["objections"][0]["id"], "O1")
            self.assertTrue(ledger["objections"][0]["evidence"][0]["quote_found"])
            self.assertEqual(len(ledger["failures"]), 1)
            self.assertEqual(ledger["failures"][0]["kind"], "schema_invalid")

            # Verify report.html includes Challenge Ledger data
            html_text = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("challenge-ledger", html_text)
            self.assertIn("Deleting old_table before backfill", html_text)

            # Record verdicts via --resolve --verdicts
            verdicts_file = Path(td) / "verdicts.json"
            verdicts_file.write_text(
                json.dumps({"O1": {"status": "confirmed", "note": "Verified step order bug in plan.md"}}),
                encoding="utf-8",
            )
            res_buf = io.StringIO()
            with (
                mock.patch.object(council, "DEFAULT_RUNS_DIR", runs_dir),
                mock.patch.object(sys, "stdout", res_buf),
            ):
                council.main(["--resolve", out_dir.name, "--verdicts", str(verdicts_file)])

            self.assertIn("Saved 1 verdict(s)", res_buf.getvalue())
            saved_verdicts = json.loads((out_dir / "verdicts.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_verdicts["O1"]["status"], "confirmed")
            updated_md = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("[CONFIRMED]", updated_md)
            self.assertIn("Verified step order bug", updated_md)


if __name__ == "__main__":
    unittest.main()
