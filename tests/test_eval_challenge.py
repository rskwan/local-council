#!/usr/bin/env python3
"""Unit tests for the Challenge evaluation harness and pilot packets."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
EVAL_DIR = REPO_ROOT / "eval"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_challenge  # noqa: E402


class PilotPacketsTests(unittest.TestCase):
    def test_pilot_packets_match_ground_truth(self) -> None:
        packets = eval_challenge.discover_packets(EVAL_DIR / "packets")
        self.assertGreaterEqual(len(packets), 4)
        gt = json.loads((EVAL_DIR / "ground_truth.json").read_text(encoding="utf-8"))
        for p in packets:
            self.assertIn(p.name, gt, f"missing ground_truth.json entry for {p.name}")
            self.assertTrue((p / "prompt.md").is_file())
            self.assertGreaterEqual(len(eval_challenge.packet_context_files(p)), 1)


class EvalHarnessTests(unittest.TestCase):
    def _build_synthetic_batch(self, batch_dir: Path) -> Path:
        raw_root = batch_dir / "raw" / "pkt-1"
        raw_root.mkdir(parents=True)

        key_data = {
            "strong_model": "claude",
            "peer_models": ["agy", "codex"],
            "packets": ["pkt-1"],
            "runs": [
                {"run_key": "R001", "packet_id": "pkt-1", "slot": "S1", "model": "claude"},
                {"run_key": "R002", "packet_id": "pkt-1", "slot": "S2", "model": "claude"},
                {"run_key": "R003", "packet_id": "pkt-1", "slot": "S3", "model": "claude"},
                {"run_key": "R004", "packet_id": "pkt-1", "slot": "M2", "model": "agy"},
                {"run_key": "R005", "packet_id": "pkt-1", "slot": "M3", "model": "codex"},
            ],
        }
        (batch_dir / "key.json").write_text(json.dumps(key_data), encoding="utf-8")

        def write_slot(slot: str, model: str, status: str, objs: list[dict[str, object]], cost: float | None = None) -> None:
            payload = {
                "run_id": f"test-{slot}",
                "label_map": {"Response A": model},
                "stage1": [{"model": model, "elapsed_sec": 42.5, "cost_usd": cost}],
                "challenge_ledger": {
                    "status": status,
                    "objections": objs,
                    "context_requests": [],
                    "failures": [] if status == "complete" else [{"kind": "schema_invalid", "error": "bad json"}],
                },
            }
            (raw_root / f"{slot}.json").write_text(json.dumps(payload), encoding="utf-8")

        # S1 finds KNOWN-1 + 1 false alarm
        write_slot("S1", "claude", "complete", [
            {"id": "O1", "raised_by": "claude", "claim": "Drops column early", "failure_scenario": "breaks old workers", "evidence": [{"source": "plan.md", "quote": "DROP COLUMN", "quote_found": True}], "check": "check deploy"},
            {"id": "O2", "raised_by": "claude", "claim": "Nitpick spacing", "failure_scenario": "cosmetic", "evidence": [], "check": ""},
        ])
        # S2 finds KNOWN-1 (duplicate root cause)
        write_slot("S2", "claude", "complete", [
            {"id": "O1", "raised_by": "claude", "claim": "Column dropped before drain", "failure_scenario": "500 errors", "evidence": [], "check": ""},
        ])
        # S3 fails with schema_invalid
        write_slot("S3", "claude", "failed", [])
        # M2 (agy) finds KNOWN-2
        write_slot("M2", "agy", "complete", [
            {"id": "O1", "raised_by": "agy", "claim": "Backfill race condition", "failure_scenario": "lost upgrade", "evidence": [], "check": ""},
        ], cost=0.0042)
        # M3 (codex) finds EXTRA-1
        write_slot("M3", "codex", "complete", [
            {"id": "O1", "raised_by": "codex", "claim": "Lock timeout risk", "failure_scenario": "blocks writes", "evidence": [], "check": ""},
        ])

        gt_path = batch_dir / "ground_truth.json"
        gt_path.write_text(json.dumps({
            "pkt-1": {
                "kind": "buggy",
                "known_defects": [
                    {"id": "KNOWN-1", "summary": "early drop"},
                    {"id": "KNOWN-2", "summary": "backfill race"},
                ],
            }
        }), encoding="utf-8")
        return gt_path

    def test_blind_export_contains_zero_identities_slots_or_costs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="council-eval-") as td:
            batch_dir = Path(td)
            self._build_synthetic_batch(batch_dir)
            items, template = eval_challenge.build_blind_export(batch_dir, seed=7)
            self.assertEqual(len(items), 5)
            self.assertEqual(len(template), 5)

            serialized = json.dumps({"items": items, "template": template})
            for forbidden in (
                "claude", "agy", "codex", "Claude", "Gemini", "Codex",
                "S1", "S2", "S3", "M2", "M3",
                "label_map", "cost_usd", "0.0042", "42.5", "elapsed_sec",
            ):
                self.assertNotIn(forbidden, serialized, f"leaked {forbidden!r} in blind export")

    def test_offline_scoring_deduplicates_issues_and_counts_failures(self) -> None:
        with tempfile.TemporaryDirectory(prefix="council-eval-") as td:
            batch_dir = Path(td)
            gt_path = self._build_synthetic_batch(batch_dir)

            verdicts = {
                "pkt-1::R001::O1": {"validity": "confirmed", "issue_id": "KNOWN-1", "severity": "high", "changed_decision": True, "note": ""},
                "pkt-1::R001::O2": {"validity": "not_actionable", "issue_id": "", "severity": "low", "changed_decision": False, "note": ""},
                "pkt-1::R002::O1": {"validity": "confirmed", "issue_id": "KNOWN-1", "severity": "high", "changed_decision": True, "note": ""},
                "pkt-1::R004::O1": {"validity": "confirmed", "issue_id": "KNOWN-2", "severity": "high", "changed_decision": True, "note": ""},
                "pkt-1::R005::O1": {"validity": "confirmed", "issue_id": "EXTRA-1", "severity": "medium", "changed_decision": False, "note": ""},
            }
            (batch_dir / "verdicts.json").write_text(json.dumps(verdicts), encoding="utf-8")

            summary = eval_challenge.score_batch(batch_dir, ground_truth_path=gt_path)
            self.assertEqual(summary["ungraded_objections"], 0)

            # S×1: avg of S1(1 known, 1 FA, 0 fail), S2(1 known, 0 FA, 0 fail), S3(0 known, 0 FA, 1 fail)
            s1 = summary["rosters"]["S×1"]
            self.assertAlmostEqual(s1["known_found"], 0.67, places=2)
            self.assertAlmostEqual(s1["false_alarms"], 0.33, places=2)
            self.assertAlmostEqual(s1["failures"], 0.33, places=2)

            # S×3: deduplicated union of S1+S2+S3 -> still 1 unique known defect (KNOWN-1), 1 FA, 1 fail
            s3 = summary["rosters"]["S×3"]
            self.assertEqual(s3["known_found"], 1.0)
            self.assertEqual(s3["extra_confirmed"], 0.0)
            self.assertEqual(s3["false_alarms"], 1.0)
            self.assertEqual(s3["failures"], 1.0)

            # Preset 3: avg of {S1,M2,M3}(2 known, 1 extra), {S2,M2,M3}(2 known, 1 extra), {S3,M2,M3}(1 known, 1 extra, 1 fail)
            p3 = summary["rosters"]["Preset 3"]
            self.assertAlmostEqual(p3["known_found"], 1.67, places=2)
            self.assertEqual(p3["extra_confirmed"], 1.0)
            self.assertAlmostEqual(p3["failures"], 0.33, places=2)

            md = eval_challenge.format_score_markdown(summary)
            self.assertIn("| **S×1** |", md)
            self.assertIn("| **S×3** |", md)
            self.assertIn("| **Preset 3** |", md)


if __name__ == "__main__":
    unittest.main()
