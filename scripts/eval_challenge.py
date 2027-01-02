#!/usr/bin/env python3
"""Offline evaluation harness for Challenge mode (`--mode challenge`).

Strictly separates three phases:
  1. `collect`      — run 5 live Challenge calls per packet (S1, S2, S3, M2, M3)
  2. `export-blind` — emit a blind grading file with zero model names, slots,
                      costs, or latencies, plus a verdicts.json template
  3. `score`        — offline deterministic scoring comparing S×1, S×3, and Preset 3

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
    timeout: int,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        str(SCRIPT_DIR / "council.py"),
        "--mode", "challenge",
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

    strong = args.strong.strip()
    peers = [p.strip() for p in args.peers.split(",") if p.strip()]
    if len(peers) != 2:
        sys.exit("error: --peers must specify exactly 2 models (e.g. agy,codex)")
    slots: list[tuple[str, str]] = [
        ("S1", strong),
        ("S2", strong),
        ("S3", strong),
        ("M2", peers[0]),
        ("M3", peers[1]),
    ]

    raw_root = batch_dir / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    # Assign opaque run_keys (R001, R002, ...) in random order so run_key cannot leak slot
    rng = random.Random(args.seed)
    all_pairs = [(p.name, slot, model) for p in packets for slot, model in slots]
    run_keys = [f"R{i:03d}" for i in range(1, len(all_pairs) + 1)]
    rng.shuffle(run_keys)

    key_entries: list[dict[str, str]] = []
    for (packet_id, slot, model), rk in zip(all_pairs, run_keys):
        key_entries.append({"run_key": rk, "packet_id": packet_id, "slot": slot, "model": model})

    key_data = {
        "strong_model": strong,
        "peer_models": peers,
        "packets": [p.name for p in packets],
        "runs": key_entries,
    }
    (batch_dir / "key.json").write_text(json.dumps(key_data, indent=2) + "\n", encoding="utf-8")

    print(f"Collecting {len(all_pairs)} Challenge runs across {len(packets)} packet(s) into {batch_dir}...")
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
            fut = pool.submit(
                _run_single_challenge,
                packet_dir=p_dir,
                model=entry["model"],
                effort=args.effort,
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


def build_blind_export(batch_dir: Path, *, seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    key_path = batch_dir / "key.json"
    if not key_path.exists():
        sys.exit(f"error: missing {key_path}")
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    raw_root = batch_dir / "raw"

    items: list[dict[str, Any]] = []
    for entry in key_data.get("runs") or []:
        packet_id = str(entry["packet_id"])
        slot = str(entry["slot"])
        run_key = str(entry["run_key"])
        raw_file = raw_root / packet_id / f"{slot}.json"
        if not raw_file.exists():
            continue
        payload = json.loads(raw_file.read_text(encoding="utf-8"))
        ledger = payload.get("challenge_ledger") or {}
        for obj in ledger.get("objections") or []:
            oid = str(obj.get("id", ""))
            item_key = f"{packet_id}::{run_key}::{oid}"
            items.append({
                "key": item_key,
                "packet_id": packet_id,
                "run_key": run_key,
                "objection_id": oid,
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
            })

    rng = random.Random(seed)
    rng.shuffle(items)

    verdicts_template: dict[str, dict[str, Any]] = {
        it["key"]: {
            "validity": "",
            "issue_id": "",
            "severity": "none",
            "changed_decision": False,
            "note": "",
        }
        for it in items
    }
    return items, verdicts_template


def cmd_export_blind(args: argparse.Namespace) -> None:
    batch_dir = Path(args.batch_dir).expanduser().resolve()
    items, template = build_blind_export(batch_dir, seed=args.seed)

    blind_path = batch_dir / "blind_grade.json"
    blind_path.write_text(
        json.dumps({"items": items}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    verdicts_path = batch_dir / "verdicts.json"
    if not verdicts_path.exists() or args.overwrite_verdicts:
        verdicts_path.write_text(
            json.dumps(template, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(items)} blind item(s) to {blind_path} and template to {verdicts_path}")
    else:
        print(f"Wrote {len(items)} blind item(s) to {blind_path} (kept existing {verdicts_path})")


def score_batch(
    batch_dir: Path,
    *,
    ground_truth_path: Path = DEFAULT_GROUND_TRUTH,
) -> dict[str, Any]:
    key_data = json.loads((batch_dir / "key.json").read_text(encoding="utf-8"))
    verdicts_path = batch_dir / "verdicts.json"
    verdicts: dict[str, dict[str, Any]] = (
        json.loads(verdicts_path.read_text(encoding="utf-8")) if verdicts_path.exists() else {}
    )
    gt: dict[str, Any] = (
        json.loads(ground_truth_path.read_text(encoding="utf-8")) if ground_truth_path.exists() else {}
    )

    raw_root = batch_dir / "raw"
    # Index runs by (packet_id, slot)
    slot_runs: dict[tuple[str, str], dict[str, Any]] = {}
    packets = list(key_data.get("packets") or [])
    ungraded = 0

    for entry in key_data.get("runs") or []:
        packet_id = str(entry["packet_id"])
        slot = str(entry["slot"])
        run_key = str(entry["run_key"])
        raw_file = raw_root / packet_id / f"{slot}.json"
        if not raw_file.exists():
            slot_runs[(packet_id, slot)] = {"failed": True, "objections": []}
            continue
        payload = json.loads(raw_file.read_text(encoding="utf-8"))
        ledger = payload.get("challenge_ledger") or {}
        failed = ledger.get("status") != "complete"
        graded_objs: list[dict[str, Any]] = []
        for obj in ledger.get("objections") or []:
            oid = str(obj.get("id", ""))
            v_key = f"{packet_id}::{run_key}::{oid}"
            v = verdicts.get(v_key) or {}
            validity = str(v.get("validity", "") or "").strip().lower()
            if not validity:
                ungraded += 1
            elif validity not in VALID_VALIDITIES:
                raise ValueError(f"invalid validity {validity!r} for {v_key}")
            graded_objs.append({
                "key": v_key,
                "validity": validity,
                "issue_id": str(v.get("issue_id", "") or "").strip(),
                "severity": str(v.get("severity", "none") or "none").strip().lower(),
                "changed_decision": bool(v.get("changed_decision", False)),
            })
        slot_runs[(packet_id, slot)] = {"failed": failed, "objections": graded_objs}

    def eval_roster_on_packet(packet_id: str, slot_list: list[str]) -> dict[str, float]:
        known_ids = {d["id"] for d in (gt.get(packet_id, {}).get("known_defects") or [])}
        confirmed_issues: set[str] = set()
        false_alarms = 0
        unresolved = 0
        failures = 0
        changed = False
        for sl in slot_list:
            sr = slot_runs.get((packet_id, sl), {"failed": True, "objections": []})
            if sr["failed"]:
                failures += 1
            for o in sr["objections"]:
                val = o["validity"]
                if val == "confirmed":
                    iid = o["issue_id"] or o["key"]
                    confirmed_issues.add(iid)
                    if o["changed_decision"]:
                        changed = True
                elif val in ("refuted", "not_actionable"):
                    false_alarms += 1
                elif val == "unresolved":
                    unresolved += 1
        known_found = len(confirmed_issues & known_ids)
        extra_confirmed = len(confirmed_issues - known_ids)
        return {
            "known_found": float(known_found),
            "known_total": float(len(known_ids)),
            "extra_confirmed": float(extra_confirmed),
            "false_alarms": float(false_alarms),
            "unresolved": float(unresolved),
            "failures": float(failures),
            "changed_decision": 1.0 if changed else 0.0,
        }

    roster_specs: dict[str, list[list[str]]] = {
        "S×1": [["S1"], ["S2"], ["S3"]],
        "S×3": [["S1", "S2", "S3"]],
        "Preset 3": [["S1", "M2", "M3"], ["S2", "M2", "M3"], ["S3", "M2", "M3"]],
    }

    totals: dict[str, dict[str, float]] = {}
    per_packet: dict[str, dict[str, dict[str, float]]] = {p: {} for p in packets}

    for r_name, combos in roster_specs.items():
        agg = {
            "known_found": 0.0,
            "known_total": 0.0,
            "extra_confirmed": 0.0,
            "false_alarms": 0.0,
            "unresolved": 0.0,
            "failures": 0.0,
            "changed_decision": 0.0,
        }
        for p in packets:
            p_avg = {k: 0.0 for k in agg}
            for combo in combos:
                res = eval_roster_on_packet(p, combo)
                for k in agg:
                    p_avg[k] += res[k] / len(combos)
            per_packet[p][r_name] = {k: round(v, 2) for k, v in p_avg.items()}
            for k in agg:
                agg[k] += p_avg[k]
        totals[r_name] = {k: round(v, 2) for k, v in agg.items()}

    return {
        "strong_model": key_data.get("strong_model", ""),
        "peer_models": key_data.get("peer_models", []),
        "packet_count": len(packets),
        "ungraded_objections": ungraded,
        "rosters": totals,
        "per_packet": per_packet,
    }


def format_score_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Challenge Eval Summary ({summary['packet_count']} packets)",
        "",
        f"- **Strong CLI (`S`):** `{summary['strong_model']}` · **Peers:** `{', '.join(summary['peer_models'])}`",
    ]
    if summary["ungraded_objections"]:
        lines.append(f"- **Warning:** {summary['ungraded_objections']} objection(s) still have empty `validity` in `verdicts.json`.")
    lines += [
        "",
        "| Roster | Known Defects Found | Extra Confirmed | False Alarms | Unresolved | Failures | Decision-Changing Packets |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("S×1", "S×3", "Preset 3"):
        r = summary["rosters"][name]
        lines.append(
            f"| **{name}** | {r['known_found']:.1f} / {r['known_total']:.0f} | {r['extra_confirmed']:.1f} "
            f"| {r['false_alarms']:.1f} | {r['unresolved']:.1f} | {r['failures']:.1f} | {r['changed_decision']:.1f} |"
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

    p_col = sub.add_parser("collect", help="Run 5 live Challenge calls per packet (S1, S2, S3, M2, M3).")
    p_col.add_argument("batch_dir", help="Directory to store raw runs and key.json")
    p_col.add_argument("--packets-dir", default=str(DEFAULT_PACKETS_DIR), help="Directory of packet folders")
    p_col.add_argument("--only", default=None, help="Comma-separated packet IDs to run")
    p_col.add_argument("--strong", default="claude", help="Strongest local CLI S (default: claude)")
    p_col.add_argument("--peers", default="agy,codex", help="Two peer CLIs for Preset 3 (default: agy,codex)")
    p_col.add_argument("--effort", default=None, help="Optional --effort passed to council.py")
    p_col.add_argument("--timeout", type=int, default=300, help="Per-call timeout in seconds")
    p_col.add_argument("--workers", type=int, default=3, help="Concurrent council calls (default: 3)")
    p_col.add_argument("--seed", type=int, default=42, help="RNG seed for opaque run_key assignment")
    p_col.add_argument("--force", action="store_true", help="Re-run slots even if output file already exists")
    p_col.set_defaults(func=cmd_collect)

    p_exp = sub.add_parser("export-blind", help="Export blind_grade.json (zero model/slot/cost leaks) and verdicts.json.")
    p_exp.add_argument("batch_dir", help="Batch directory created by collect")
    p_exp.add_argument("--seed", type=int, default=42, help="RNG seed for shuffling blind grading items")
    p_exp.add_argument("--overwrite-verdicts", action="store_true", help="Overwrite existing verdicts.json template")
    p_exp.set_defaults(func=cmd_export_blind)

    p_sc = sub.add_parser("score", help="Score verdicts.json offline (S×1 vs S×3 vs Preset 3).")
    p_sc.add_argument("batch_dir", help="Batch directory with raw/, key.json, and verdicts.json")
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
