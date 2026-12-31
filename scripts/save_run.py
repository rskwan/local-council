#!/usr/bin/env python3
"""Add a --no-trace council run to the web UI's history, from its JSON output.

Usage: python3 -I save_run.py RUN.json

Writes the same files a normal run saves, in ~/.local/share/council/runs/<run_id>/,
so `council --ui`, `council --list` and `council --show` all find it.
"""
import json
import sys
from pathlib import Path


def _import_council():
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir,
        (Path.home() / ".local" / "bin" / "council").resolve().parent,
        Path.home() / ".gemini" / "config" / "skills" / "council" / "scripts",
    ]
    for candidate in candidates:
        if (candidate / "council.py").exists():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            import council  # type: ignore[import-not-found]
            return council
    sys.exit("error: could not locate council.py alongside save_run.py or ~/.local/bin/council")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    sys.dont_write_bytecode = True
    council = _import_council()

    run = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    run_id = run["run_id"]
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        sys.exit(f"error: unsafe run id: {run_id!r}")
    out = council.DEFAULT_RUNS_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    stage1 = [council.ModelResult(**r) for r in run["stage1"]]
    reviews = [council.ModelResult(**r) for r in run["peer_reviews"]]
    synthesis = council.ModelResult(**run["synthesis"]) if run["synthesis"] else None
    files = {"dir": str(out)}

    def write(key, name, text):
        (out / name).write_text(text, encoding="utf-8")
        files[key] = str(out / name)

    def save(key, name, title, res):
        body = res.output if res.ok else f"ERROR: {res.error}"
        write(key, name, f"# {title}\n\n{body}\n")

    write("question", "question.md", run["question"] + "\n")
    for r in stage1:
        save(r.model, f"{council.model_file_stem(r.model)}.md", f"{r.display_name} ({r.label or 'failed'})", r)
    for r in reviews:
        save(f"peer_review_{r.model}", f"peer-review-{council.model_file_stem(r.model)}.md",
             f"Peer Review — {r.display_name}", r)
    if synthesis:
        save("synthesis", "synthesis.md", f"Synthesis ({synthesis.display_name})", synthesis)
    write("report_md", "report.md", council.build_report_markdown(
        run_id=run_id, timestamp=run["timestamp"], question=run["question"], mode=run["mode"],
        pipeline=run["pipeline"], synthesizer=run["synthesizer"], stage1_results=stage1,
        peer_results=reviews, synthesis=synthesis, label_map=run["label_map"]))
    run["files"] = files
    write("report_html", "report.html", council.build_report_html(run))
    files["run_json"] = str(out / "run.json")
    (out / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    results = stage1 + reviews + ([synthesis] if synthesis else [])
    failed = [r.display_name for r in results if not r.ok]
    print("Key:", ", ".join(f"{k} = {council.display_name_for(v)}" for k, v in run["label_map"].items()))
    print("Failed:", ", ".join(failed) or "none")
    print(f"OpenRouter cost: ${sum(r.cost_usd or 0 for r in results):.4f}")
    print("Saved in", out)
    print("In the web UI:", f"http://127.0.0.1:8765/runs/{run_id}/report.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
