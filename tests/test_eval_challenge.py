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
                {"packet_id": "pkt-1", "slot": "S1", "model": "claude", "max_objections": 3},
                {"packet_id": "pkt-1", "slot": "S2", "model": "claude", "max_objections": 3},
                {"packet_id": "pkt-1", "slot": "S3", "model": "claude", "max_objections": 3},
                {"packet_id": "pkt-1", "slot": "S9", "model": "claude", "max_objections": 9},
                {"packet_id": "pkt-1", "slot": "M2", "model": "agy", "max_objections": 3},
                {"packet_id": "pkt-1", "slot": "M3", "model": "codex", "max_objections": 3},
            ],
        }
        (batch_dir / "key.json").write_text(json.dumps(key_data), encoding="utf-8")

        def write_slot(
            slot: str,
            model: str,
            status: str,
            objs: list[dict[str, object]],
            *,
            ctx_reqs: list[dict[str, object]] | None = None,
            cost: float | None = None,
        ) -> None:
            payload = {
                "run_id": f"test-{slot}",
                "label_map": {"Response A": model},
                "stage1": [{"model": model, "elapsed_sec": 42.5, "cost_usd": cost}],
                "challenge_ledger": {
                    "status": status,
                    "objections": objs,
                    "context_requests": ctx_reqs or [],
                    "failures": [] if status == "complete" else [{"kind": "schema_invalid", "error": "bad json"}],
                },
            }
            (raw_root / f"{slot}.json").write_text(json.dumps(payload), encoding="utf-8")

        # S1 finds KNOWN-1 + 1 refuted objection that HAD a matched quote (tests quote_found_refuted!)
        write_slot("S1", "claude", "complete", [
            {"id": "O1", "kind": "defect", "raised_by": "claude", "claim": "Drops column early", "failure_scenario": "breaks old workers", "evidence": [{"source": "plan.md", "quote": "DROP COLUMN", "quote_found": True}], "check": "check deploy"},
            {"id": "O2", "kind": "defect", "raised_by": "claude", "claim": "False claim with real quote", "failure_scenario": "wrong reading", "evidence": [{"source": "plan.md", "quote": "Step 1", "quote_found": True}], "check": ""},
        ])
        # S2 finds KNOWN-1 (duplicate root cause) + same false alarm cluster FA-1
        write_slot("S2", "claude", "complete", [
            {"id": "O1", "kind": "defect", "raised_by": "claude", "claim": "Column dropped before drain", "failure_scenario": "500 errors", "evidence": [], "check": ""},
            {"id": "O2", "kind": "defect", "raised_by": "claude", "claim": "Same false claim", "failure_scenario": "wrong reading", "evidence": [], "check": ""},
        ])
        # S3 fails with schema_invalid
        write_slot("S3", "claude", "failed", [])
        # S9 (single 9-objection run) finds KNOWN-1 + KNOWN-2
        write_slot("S9", "claude", "complete", [
            {"id": "O1", "kind": "defect", "raised_by": "claude", "claim": "Early column drop", "failure_scenario": "breaks workers", "evidence": [], "check": ""},
            {"id": "O2", "kind": "omission", "raised_by": "claude", "claim": "Backfill race", "failure_scenario": "lost upgrade", "evidence": [], "check": ""},
        ], ctx_reqs=[{"need": "Show worker deploy timeout"}])
        # M2 (agy) finds KNOWN-2
        write_slot("M2", "agy", "complete", [
            {"id": "O1", "kind": "defect", "raised_by": "agy", "claim": "Backfill race condition", "failure_scenario": "lost upgrade", "evidence": [], "check": ""},
        ], cost=0.0042)
        # M3 (codex) finds EXTRA-1
        write_slot("M3", "codex", "complete", [
            {"id": "O1", "kind": "defect", "raised_by": "codex", "claim": "Lock timeout risk", "failure_scenario": "blocks writes", "evidence": [], "check": ""},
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

    def test_blind_export_uses_opaque_ids_and_leaks_nothing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="council-eval-") as td:
            batch_dir = Path(td)
            self._build_synthetic_batch(batch_dir)
            items, item_key, template = eval_challenge.build_blind_export(batch_dir, seed=7)
            self.assertEqual(len(items), 8)
            self.assertEqual(len(item_key), 8)
            self.assertEqual(len(template), 8)
            self.assertTrue(all(it["item_id"].startswith("ITEM-") for it in items))
            self.assertTrue(all("run_key" not in it and "slot" not in it for it in items))

            serialized = json.dumps({"items": items, "template": template})
            for forbidden in (
                "claude", "agy", "codex", "Claude", "Gemini", "Codex",
                "S1", "S2", "S3", "S9", "M2", "M3",
                "run_key", "label_map", "cost_usd", "0.0042", "42.5", "elapsed_sec",
            ):
                self.assertNotIn(forbidden, serialized, f"leaked {forbidden!r} in blind export")

    def test_offline_scoring_all_four_rosters_and_new_metrics(self) -> None:
        with tempfile.TemporaryDirectory(prefix="council-eval-") as td:
            batch_dir = Path(td)
            gt_path = self._build_synthetic_batch(batch_dir)
            _, item_key, _ = eval_challenge.build_blind_export(batch_dir, seed=7)
            (batch_dir / "item_key.json").write_text(json.dumps(item_key), encoding="utf-8")

            # Build verdicts keyed by opaque ITEM-xxx IDs
            slot_oid_to_verdict = {
                ("S1", "O1"): {"validity": "confirmed", "issue_id": "KNOWN-1", "severity": "high", "changed_decision": True, "note": ""},
                ("S1", "O2"): {"validity": "refuted", "issue_id": "FA-1", "severity": "none", "changed_decision": False, "note": "quote existed but claim wrong"},
                ("S2", "O1"): {"validity": "confirmed", "issue_id": "KNOWN-1", "severity": "high", "changed_decision": True, "note": ""},
                ("S2", "O2"): {"validity": "refuted", "issue_id": "FA-1", "severity": "none", "changed_decision": False, "note": "duplicate false alarm"},
                ("S9", "O1"): {"validity": "confirmed", "issue_id": "KNOWN-1", "severity": "high", "changed_decision": True, "note": ""},
                ("S9", "O2"): {"validity": "confirmed", "issue_id": "KNOWN-2", "severity": "high", "changed_decision": True, "note": ""},
                ("M2", "O1"): {"validity": "confirmed", "issue_id": "KNOWN-2", "severity": "high", "changed_decision": True, "note": ""},
                ("M3", "O1"): {"validity": "confirmed", "issue_id": "EXTRA-1", "severity": "medium", "changed_decision": False, "note": ""},
            }
            verdicts = {
                item_id: slot_oid_to_verdict[(meta["slot"], meta["objection_id"])]
                for item_id, meta in item_key.items()
            }
            (batch_dir / "verdicts.json").write_text(json.dumps(verdicts), encoding="utf-8")

            summary = eval_challenge.score_batch(batch_dir, ground_truth_path=gt_path)
            self.assertEqual(summary["ungraded_objections"], 0)

            # S×3: 1 unique known defect, 2 raw false alarms deduplicated to 1 FA cluster, 1 quote_found_refuted, 1 failure
            s3 = summary["rosters"]["S×3"]
            self.assertEqual(s3["known_found"], 1.0)
            self.assertEqual(s3["false_alarms"], 2.0)
            self.assertEqual(s3["false_alarm_clusters"], 1.0)
            self.assertEqual(s3["quote_found_refuted"], 1.0)
            self.assertEqual(s3["failures"], 1.0)

            # S×1 (9-obj): 2/2 known defects, 1 context request, 0 failures
            s9 = summary["rosters"]["S×1 (9-obj)"]
            self.assertEqual(s9["known_found"], 2.0)
            self.assertEqual(s9["mean_packet_recall"], 1.0)
            self.assertEqual(s9["context_requests"], 1.0)

            # Preset 3 vs S×3 paired recall diff: (5/6 - 1/2) = +0.333
            self.assertAlmostEqual(summary["paired_recall_diff_preset3_minus_s3"]["mean"], 0.333, places=3)

            md = eval_challenge.format_score_markdown(summary)
            self.assertIn("| **S×1 (9-obj)** |", md)
            self.assertIn("Quote-Matched Refuted", md)


if __name__ == "__main__":
    unittest.main()
