#!/usr/bin/env python3
"""Offline evaluation harness for Challenge mode (`--mode challenge`).

Strictly separates three phases:
  1. `collect`      — run 6 live Challenge calls per packet (S1, S2, S3, S9, M2, M3)
  2. `export-blind` — emit identity-masked blind_grade.json with opaque ITEM-xxx IDs
                      (zero model names, slots, run_keys, costs, or latencies)
  3. `score`        — offline deterministic scoring comparing S×1, S×1 (9-obj),
                      S×3, and Preset 3, with paired per-packet differences and
                      quote_found-but-refuted tracking

Zero third-party dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_PACKETS_DIR = REPO_ROOT / "eval" / "packets"
DEFAULT_GROUND_TRUTH = REPO_ROOT / "eval" / "ground_truth.json"

VALID_VALIDITIES = ("confirmed", "refuted", "unresolved", "not_actionable")
VALID_SEVERITIES = ("high", "medium", "low", "none")


def discover_packets(packets_dir: Path, only: list[str] | None = None) -> list[Path]:
    if not packets_dir.is_dir():
        sys.exit(f"error: packets directory not found: {packets_dir}")
    dirs = sorted(p for p in packets_dir.iterdir() if p.is_dir() and (p / "prompt.md").is_file())
    if only:
        wanted = {x.strip() for x in only if x.strip()}
        dirs = [d for d in dirs if d.name in wanted]
    if not dirs:
        sys.exit(f"error: no valid packet directories (with prompt.md) found in {packets_dir}")
    return dirs


def packet_context_files(packet_dir: Path) -> list[Path]:
    return sorted(
        p for p in packet_dir.iterdir()
        if p.is_file() and p.name != "prompt.md" and not p.name.startswith(".")
    )


def _run_single_challenge(
    *,
    packet_dir: Path,
    model: str,
    effort: str | None,
    max_objections: int,
    timeout: int,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        str(SCRIPT_DIR / "council.py"),
        "--mode", "challenge",
        "--max-objections", str(max_objections),
        "--models", model,
        "--synthesizer", "none",
        "--no-save",
        "--format", "json",
        "--timeout", str(timeout),
        "-f", str(packet_dir / "prompt.md"),
    ]
    if effort:
        cmd += ["--effort", effort]
    for ctx in packet_context_files(packet_dir):
        cmd += ["-c", str(ctx)]

    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout + 30, check=False)
    if proc.returncode != 0 and not proc.stdout.strip():
        return {
            "ok": False,
            "error": (proc.stderr or f"council exited with code {proc.returncode}").strip()[-800:],
            "challenge_ledger": {
                "status": "failed",
                "objections": [],
                "context_requests": [],
                "failures": [{"kind": "error", "error": (proc.stderr or "CLI error").strip()[-400:]}],
            },
        }
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "error": f"invalid JSON from council.py: {exc}",
            "challenge_ledger": {
                "status": "failed",
                "objections": [],
                "context_requests": [],
                "failures": [{"kind": "error", "error": f"invalid JSON from council.py: {exc}"}],
            },
        }
    return payload


def cmd_collect(args: argparse.Namespace) -> None:
    batch_dir = Path(args.batch_dir).expanduser().resolve()
    packets_dir = Path(args.packets_dir).expanduser().resolve()
    only = [x.strip() for x in args.only.split(",")] if args.only else None
    packets = discover_packets(packets_dir, only=only)

    incumbent = args.strong.strip()
    peers = [p.strip() for p in args.peers.split(",") if p.strip()]
    if len(peers) != 2:
        sys.exit("error: --peers must specify exactly 2 models (e.g. agy,codex)")

    # (slot, model, max_objections, effort_override)
    slots: list[tuple[str, str, int, str | None]] = [
        ("S1", incumbent, 3, args.effort),
        ("S2", incumbent, 3, args.effort),
        ("S3", incumbent, 3, args.effort),
        ("S9", incumbent, 9, args.s9_effort),
        ("M2", peers[0], 3, args.effort),
        ("M3", peers[1], 3, args.effort),
    ]

    raw_root = batch_dir / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    key_entries: list[dict[str, Any]] = [
        {"packet_id": p.name, "slot": slot, "model": model, "max_objections": max_obj}
        for p in packets
        for slot, model, max_obj, _ in slots
    ]
    key_data = {
        "strong_model": incumbent,
        "peer_models": peers,
        "packets": [p.name for p in packets],
        "runs": key_entries,
    }
    (batch_dir / "key.json").write_text(json.dumps(key_data, indent=2) + "\n", encoding="utf-8")

    slot_meta = {s: (m, mo, eff) for s, m, mo, eff in slots}
    print(f"Collecting {len(key_entries)} Challenge runs across {len(packets)} packet(s) into {batch_dir}...")
    packet_map = {p.name: p for p in packets}

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {}
        for entry in key_entries:
            p_dir = packet_map[entry["packet_id"]]
            out_file = raw_root / entry["packet_id"] / f"{entry['slot']}.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            if out_file.exists() and not args.force:
                print(f"  [skip] {entry['packet_id']} {entry['slot']} ({entry['model']}) already exists")
                continue
            model, max_obj, eff = slot_meta[entry["slot"]]
            fut = pool.submit(
                _run_single_challenge,
                packet_dir=p_dir,
                model=model,
                effort=eff,
                max_objections=max_obj,
                timeout=args.timeout,
            )
            futs[fut] = (entry, out_file)

        for fut in as_completed(futs):
            entry, out_file = futs[fut]
            res = fut.result()
            out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            ledger = res.get("challenge_ledger") or {}
            n_obj = len(ledger.get("objections") or [])
            st = ledger.get("status", "failed")
            print(f"  [done] {entry['packet_id']} {entry['slot']} ({entry['model']}): {st}, {n_obj} objection(s)")

    print(f"\nCollection complete. Next: python3 -I scripts/eval_challenge.py export-blind {batch_dir}")


def build_blind_export(
    batch_dir: Path,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]], dict[str, dict[str, Any]]]:
    """Return (blind_items, private_item_key, verdicts_template).

    blind_items uses fully opaque ITEM-xxx IDs and contains ZERO model names,
    slot names, run_keys, label_maps, costs, or latencies.
    """
    key_path = batch_dir / "key.json"
    if not key_path.exists():
        sys.exit(f"error: missing {key_path}")
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    raw_root = batch_dir / "raw"

    raw_items: list[tuple[dict[str, str], dict[str, Any]]] = []
    for entry in key_data.get("runs") or []:
        packet_id = str(entry["packet_id"])
        slot = str(entry["slot"])
        raw_file = raw_root / packet_id / f"{slot}.json"
        if not raw_file.exists():
            continue
        payload = json.loads(raw_file.read_text(encoding="utf-8"))
        ledger = payload.get("challenge_ledger") or {}
        for obj in ledger.get("objections") or []:
            oid = str(obj.get("id", ""))
            priv = {"packet_id": packet_id, "slot": slot, "objection_id": oid}
            pub = {
                "packet_id": packet_id,
                "kind": str(obj.get("kind", "defect") or "defect"),
                "claim": str(obj.get("claim", "")),
                "failure_scenario": str(obj.get("failure_scenario", "")),
                "evidence": [
                    {
                        "source": str(ev.get("source", "")),
                        "quote": str(ev.get("quote", "")),
                        "quote_found": bool(ev.get("quote_found", False)),
                    }
                    for ev in (obj.get("evidence") or [])
                    if isinstance(ev, dict)
                ],
                "check": str(obj.get("check", "")),
            }
            raw_items.append((priv, pub))

    rng = random.Random(seed)
    rng.shuffle(raw_items)

    blind_items: list[dict[str, Any]] = []
    item_key: dict[str, dict[str, str]] = {}
    verdicts_template: dict[str, dict[str, Any]] = {}

    for idx, (priv, pub) in enumerate(raw_items, 1):
        item_id = f"ITEM-{idx:03d}"
        item_key[item_id] = priv
        blind_items.append({"item_id": item_id, **pub})
        verdicts_template[item_id] = {
            "validity": "",
            "issue_id": "",
            "severity": "none",
            "changed_decision": False,
            "note": "",
        }

    return blind_items, item_key, verdicts_template


def cmd_export_blind(args: argparse.Namespace) -> None:
    batch_dir = Path(args.batch_dir).expanduser().resolve()
    blind_items, item_key, template = build_blind_export(batch_dir, seed=args.seed)

    blind_path = batch_dir / "blind_grade.json"
    blind_path.write_text(
        json.dumps({"items": blind_items}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (batch_dir / "item_key.json").write_text(
        json.dumps(item_key, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    verdicts_path = batch_dir / "verdicts.json"
    if not verdicts_path.exists() or args.overwrite_verdicts:
        verdicts_path.write_text(
            json.dumps(template, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(blind_items)} identity-masked item(s) to {blind_path} and template to {verdicts_path}")
    else:
        print(f"Wrote {len(blind_items)} identity-masked item(s) to {blind_path} (kept existing {verdicts_path})")


def score_batch(
    batch_dir: Path,
    *,
    ground_truth_path: Path = DEFAULT_GROUND_TRUTH,
) -> dict[str, Any]:
    key_data = json.loads((batch_dir / "key.json").read_text(encoding="utf-8"))
    item_key_path = batch_dir / "item_key.json"
    item_key: dict[str, dict[str, str]] = (
        json.loads(item_key_path.read_text(encoding="utf-8")) if item_key_path.exists() else {}
    )
    # Reverse lookup: (packet_id, slot, objection_id) -> item_id
    rev_item_key: dict[tuple[str, str, str], str] = {
        (v["packet_id"], v["slot"], v["objection_id"]): k
        for k, v in item_key.items()
    }

    verdicts_path = batch_dir / "verdicts.json"
    verdicts: dict[str, dict[str, Any]] = (
        json.loads(verdicts_path.read_text(encoding="utf-8")) if verdicts_path.exists() else {}
    )
    gt: dict[str, Any] = (
        json.loads(ground_truth_path.read_text(encoding="utf-8")) if ground_truth_path.exists() else {}
    )

    raw_root = batch_dir / "raw"
    slot_runs: dict[tuple[str, str], dict[str, Any]] = {}
    packets = list(key_data.get("packets") or [])
    present_slots: set[str] = set()
    ungraded = 0

    for entry in key_data.get("runs") or []:
        packet_id = str(entry["packet_id"])
        slot = str(entry["slot"])
        present_slots.add(slot)
        raw_file = raw_root / packet_id / f"{slot}.json"
        if not raw_file.exists():
            slot_runs[(packet_id, slot)] = {"failed": True, "objections": [], "context_requests": 0}
            continue
        payload = json.loads(raw_file.read_text(encoding="utf-8"))
        ledger = payload.get("challenge_ledger") or {}
        failed = ledger.get("status") != "complete"
        n_ctx_reqs = len(ledger.get("context_requests") or [])
        graded_objs: list[dict[str, Any]] = []
        for obj in ledger.get("objections") or []:
            oid = str(obj.get("id", ""))
            item_id = rev_item_key.get((packet_id, slot, oid), "")
            v = verdicts.get(item_id) or {}
            validity = str(v.get("validity", "") or "").strip().lower()
            if not validity:
                ungraded += 1
            elif validity not in VALID_VALIDITIES:
                raise ValueError(f"invalid validity {validity!r} for {item_id or oid}")
            has_matched_quote = any(
                bool(ev.get("quote_found")) for ev in (obj.get("evidence") or []) if isinstance(ev, dict)
            )
            graded_objs.append({
                "key": item_id or f"{packet_id}:{slot}:{oid}",
                "validity": validity,
                "issue_id": str(v.get("issue_id", "") or "").strip(),
                "severity": str(v.get("severity", "none") or "none").strip().lower(),
                "changed_decision": bool(v.get("changed_decision", False)),
                "has_matched_quote": has_matched_quote,
            })
        slot_runs[(packet_id, slot)] = {
            "failed": failed,
            "objections": graded_objs,
            "context_requests": n_ctx_reqs,
        }

    def eval_roster_on_packet(packet_id: str, slot_list: list[str]) -> dict[str, float]:
        known_ids = {d["id"] for d in (gt.get(packet_id, {}).get("known_defects") or [])}
        confirmed_issues: set[str] = set()
        fa_clusters: set[str] = set()
        false_alarms_raw = 0
        quote_found_refuted = 0
        unresolved = 0
        failures = 0
        ctx_reqs = 0
        changed = False
        for sl in slot_list:
            sr = slot_runs.get((packet_id, sl), {"failed": True, "objections": [], "context_requests": 0})
            if sr["failed"]:
                failures += 1
            ctx_reqs += int(sr.get("context_requests", 0))
            for o in sr["objections"]:
                val = o["validity"]
                if val == "confirmed":
                    iid = o["issue_id"] or o["key"]
                    confirmed_issues.add(iid)
                    if o["changed_decision"]:
                        changed = True
                elif val in ("refuted", "not_actionable"):
                    false_alarms_raw += 1
                    fa_clusters.add(o["issue_id"] or o["key"])
                    if val == "refuted" and o["has_matched_quote"]:
                        quote_found_refuted += 1
                elif val == "unresolved":
                    unresolved += 1
        known_found = len(confirmed_issues & known_ids)
        extra_confirmed = len(confirmed_issues - known_ids)
        return {
            "known_found": float(known_found),
            "known_total": float(len(known_ids)),
            "recall": (known_found / len(known_ids)) if known_ids else 0.0,
            "extra_confirmed": float(extra_confirmed),
            "false_alarms": float(false_alarms_raw),
            "false_alarm_clusters": float(len(fa_clusters)),
            "quote_found_refuted": float(quote_found_refuted),
            "unresolved": float(unresolved),
            "context_requests": float(ctx_reqs),
            "failures": float(failures),
            "changed_decision": 1.0 if changed else 0.0,
        }

    roster_specs: dict[str, list[list[str]]] = {
        "S×1": [["S1"], ["S2"], ["S3"]],
    }
    if "S9" in present_slots:
        roster_specs["S×1 (9-obj)"] = [["S9"]]
    roster_specs["S×3"] = [["S1", "S2", "S3"]]
    roster_specs["Preset 3"] = [["S1", "M2", "M3"], ["S2", "M2", "M3"], ["S3", "M2", "M3"]]

    metric_keys = (
        "known_found",
        "known_total",
        "extra_confirmed",
        "false_alarms",
        "false_alarm_clusters",
        "quote_found_refuted",
        "unresolved",
        "context_requests",
        "failures",
        "changed_decision",
    )

    totals: dict[str, dict[str, float]] = {}
    per_packet: dict[str, dict[str, dict[str, float]]] = {p: {} for p in packets}
    defective_packets = [p for p in packets if gt.get(p, {}).get("known_defects")]

    for r_name, combos in roster_specs.items():
        agg = {k: 0.0 for k in metric_keys}
        recall_sum = 0.0
        for p in packets:
            p_avg = {k: 0.0 for k in (*metric_keys, "recall")}
            for combo in combos:
                res = eval_roster_on_packet(p, combo)
                for k in p_avg:
                    p_avg[k] += res[k] / len(combos)
            per_packet[p][r_name] = {k: round(v, 3) for k, v in p_avg.items()}
            for k in metric_keys:
                agg[k] += p_avg[k]
            if p in defective_packets:
                recall_sum += p_avg["recall"]
        totals[r_name] = {k: round(v, 2) for k, v in agg.items()}
        totals[r_name]["mean_packet_recall"] = (
            round(recall_sum / len(defective_packets), 3) if defective_packets else 0.0
        )

    # Paired per-packet recall difference: Preset 3 minus S×3 across defective packets
    paired_diffs = [
        round(per_packet[p]["Preset 3"]["recall"] - per_packet[p]["S×3"]["recall"], 3)
        for p in defective_packets
    ]
    mean_paired_diff = round(sum(paired_diffs) / len(paired_diffs), 3) if paired_diffs else 0.0

    return {
        "strong_model": key_data.get("strong_model", ""),
        "peer_models": key_data.get("peer_models", []),
        "packet_count": len(packets),
        "defective_packet_count": len(defective_packets),
        "ungraded_objections": ungraded,
        "paired_recall_diff_preset3_minus_s3": {
            "mean": mean_paired_diff,
            "per_packet": dict(zip(defective_packets, paired_diffs)),
        },
        "rosters": totals,
        "per_packet": per_packet,
    }


def format_score_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Challenge Eval Summary ({summary['packet_count']} packets, {summary['defective_packet_count']} with known defects)",
        "",
        f"- **Incumbent (`S`):** `{summary['strong_model']}` · **Peers:** `{', '.join(summary['peer_models'])}`",
        f"- **Paired packet-recall diff (`Preset 3 − S×3`):** `{summary['paired_recall_diff_preset3_minus_s3']['mean']:+.3f}`",
    ]
    if summary["ungraded_objections"]:
        lines.append(f"- **Warning:** {summary['ungraded_objections']} objection(s) still have empty `validity` in `verdicts.json`.")
    lines += [
        "",
        "| Roster | Known Found | Mean Recall | Extra Conf. | False Alarms (raw/uniq) | Quote-Matched Refuted | Ctx Reqs | Failures | Decision-Changing |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in summary["rosters"].items():
        lines.append(
            f"| **{name}** | {r['known_found']:.1f} / {r['known_total']:.0f} "
            f"| {r['mean_packet_recall']:.1%} | {r['extra_confirmed']:.1f} "
            f"| {r['false_alarms']:.1f} / {r['false_alarm_clusters']:.1f} "
            f"| {r['quote_found_refuted']:.1f} | {r['context_requests']:.1f} "
            f"| {r['failures']:.1f} | {r['changed_decision']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def cmd_score(args: argparse.Namespace) -> None:
    batch_dir = Path(args.batch_dir).expanduser().resolve()
    gt_path = Path(args.ground_truth).expanduser().resolve()
    summary = score_batch(batch_dir, ground_truth_path=gt_path)
    if args.format == "json":
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(format_score_markdown(summary))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="eval_challenge",
        description="Offline evaluation harness for local-council Challenge mode (collect -> export-blind -> score).",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Run 6 live Challenge calls per packet (S1, S2, S3, S9, M2, M3).")
    p_col.add_argument("batch_dir", help="Directory to store raw runs and key.json")
    p_col.add_argument("--packets-dir", default=str(DEFAULT_PACKETS_DIR), help="Directory of packet folders")
    p_col.add_argument("--only", default=None, help="Comma-separated packet IDs to run")
    p_col.add_argument("--strong", default="claude", help="Incumbent local CLI S (default: claude)")
    p_col.add_argument("--peers", default="agy,codex", help="Two peer CLIs for Preset 3 (default: agy,codex)")
    p_col.add_argument("--effort", default=None, help="Optional --effort passed to standard 3-objection calls")
    p_col.add_argument("--s9-effort", default="high", help="Effort for the single 9-objection incumbent call S9 (default: high)")
    p_col.add_argument("--timeout", type=int, default=300, help="Per-call timeout in seconds")
    p_col.add_argument("--workers", type=int, default=3, help="Concurrent council calls (default: 3)")
    p_col.add_argument("--force", action="store_true", help="Re-run slots even if output file already exists")
    p_col.set_defaults(func=cmd_collect)

    p_exp = sub.add_parser("export-blind", help="Export identity-masked blind_grade.json (opaque ITEM-xxx IDs) and verdicts.json.")
    p_exp.add_argument("batch_dir", help="Batch directory created by collect")
    p_exp.add_argument("--seed", type=int, default=42, help="RNG seed for shuffling blind grading items")
    p_exp.add_argument("--overwrite-verdicts", action="store_true", help="Overwrite existing verdicts.json template")
    p_exp.set_defaults(func=cmd_export_blind)

    p_sc = sub.add_parser("score", help="Score verdicts.json offline (S×1 vs S×1(9-obj) vs S×3 vs Preset 3).")
    p_sc.add_argument("batch_dir", help="Batch directory with raw/, key.json, item_key.json, and verdicts.json")
    p_sc.add_argument("--ground-truth", default=str(DEFAULT_GROUND_TRUTH), help="Path to ground_truth.json")
    p_sc.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_sc.set_defaults(func=cmd_score)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
