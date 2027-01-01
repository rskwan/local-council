#!/usr/bin/env python3
"""Lightweight local web UI for the Multi-Model Council CLI (`council --ui`).

Zero third-party dependencies — Python stdlib `ThreadingHTTPServer` bound strictly
to 127.0.0.1. Lets you:
  - Type a prompt (and optionally attach context files)
  - Pick which models are in the council (local CLIs + OpenRouter aliases + custom slugs)
  - Pick the synthesizer from a dropdown (and optionally save defaults)
  - Watch live per-model progress and open the generated report immediately
  - Browse recent saved council runs
"""
from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import council as council_mod  # noqa: E402


@dataclass
class JobState:
    job_id: str
    status: str = "running"  # running | done | error | cancelled
    logs: list[str] = field(default_factory=list)
    run_id: str = ""
    report_html_url: str = ""
    report_md_url: str = ""
    report_html_path: str = ""
    report_md_path: str = ""
    memory_html: str = ""
    memory_md: str = ""
    no_trace: bool = False
    synthesis_md: str = ""
    label_map: dict[str, str] = field(default_factory=dict)
    display_names: dict[str, str] = field(default_factory=dict)
    error: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    proc: subprocess.Popen[str] | None = None


JOBS: dict[str, JobState] = {}
JOBS_LOCK = threading.Lock()
MAX_STORED_JOBS = 20
UI_CSRF_TOKEN = secrets.token_urlsafe(24)


def _evict_old_jobs() -> None:
    """Keep JOBS bounded in memory; caller must hold JOBS_LOCK."""
    finished = [
        (j.finished_at or j.started_at, jid)
        for jid, j in JOBS.items()
        if j.status != "running"
    ]
    if len(finished) <= MAX_STORED_JOBS:
        return
    finished.sort()
    for _, jid in finished[: len(finished) - MAX_STORED_JOBS]:
        JOBS.pop(jid, None)


def _terminate_proc_group(proc: subprocess.Popen[str]) -> None:
    """Terminate the council subprocess and its entire process group (child CLIs)."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return

    def _force_kill_later() -> None:
        if proc.poll() is None:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                pass

    t = threading.Timer(5.0, _force_kill_later)
    t.daemon = True
    t.start()


def list_recent_runs(limit: int = 25) -> list[dict[str, str]]:
    runs_dir = council_mod.DEFAULT_RUNS_DIR
    try:
        if not runs_dir.exists():
            return []
        dirs = sorted((p for p in runs_dir.iterdir() if p.is_dir()), reverse=True)
    except OSError:
        return []
    out: list[dict[str, str]] = []
    for d in dirs[:limit]:
        html_ok = (d / "report.html").exists()
        md_ok = (d / "report.md").exists()
        if not html_ok and not md_ok:
            continue
        question = d.name
        pipeline = ""
        timestamp = ""
        meta_path = d / "run.json"
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                question = str(data.get("question", "")).replace("\n", " ").strip() or d.name
                pipeline = str(data.get("pipeline", ""))
                timestamp = str(data.get("timestamp", ""))
            except Exception:  # noqa: BLE001
                pass
        out.append({
            "run_id": d.name,
            "question": question[:140] + ("..." if len(question) > 140 else ""),
            "pipeline": pipeline,
            "timestamp": timestamp,
            "html_url": f"/runs/{urllib.parse.quote(d.name)}/report.html" if html_ok else "",
            "md_url": f"/runs/{urllib.parse.quote(d.name)}/report.md" if md_ok else "",
        })
    return out


def build_config_payload() -> dict[str, object]:
    cfg = council_mod.load_config()
    reg = council_mod.REGISTRY
    aliases = council_mod.get_or_aliases(cfg)
    resolved_presets = council_mod.get_presets(cfg)
    or_configured = bool(council_mod.get_openrouter_key(cfg))
    defaults = council_mod.resolve_default_models(cfg)
    default_syn = council_mod.resolve_default_synthesizer(cfg)

    models_catalog: list[dict[str, object]] = []
    for spec in reg.models:
        if spec.kind == "local":
            found = council_mod.find_bin(spec.id)
            models_catalog.append({
                "id": spec.id,
                "label": spec.display_name,
                "kind": "local",
                "slug": found or "not found",
                "available": bool(found),
                "meta": spec.to_ui_meta(),
            })
        else:
            models_catalog.append({
                "id": spec.id,
                "label": spec.display_name,
                "kind": "openrouter",
                "slug": aliases.get(spec.id, spec.slug),
                "available": or_configured,
                "meta": spec.to_ui_meta(),
            })

    known_ids = {m["id"] for m in models_catalog}
    # Include any custom aliases added in config.json
    for alias, slug in aliases.items():
        if alias not in known_ids:
            models_catalog.append({
                "id": alias,
                "label": council_mod.display_name_for(alias),
                "kind": "openrouter",
                "slug": slug,
                "available": or_configured,
                "meta": {},
            })
            known_ids.add(alias)

    # Include any custom default models not already listed
    for m in defaults:
        if m not in known_ids:
            models_catalog.append({
                "id": m,
                "label": council_mod.display_name_for(m),
                "kind": "openrouter",
                "slug": council_mod.resolve_or_slug(m, None, aliases),
                "available": or_configured,
                "meta": {},
            })
            known_ids.add(m)

    presets: dict[str, dict[str, object]] = {
        "default": {
            "label": f"Default ({len(defaults)})",
            "models": defaults,
            "description": "",
        },
    }
    for pid, pspec in resolved_presets.items():
        presets[pid] = {
            "label": pspec.label,
            "models": list(pspec.models),
            "description": pspec.description,
        }

    return {
        "models": models_catalog,
        "default_models": defaults,
        "default_synthesizer": default_syn,
        "efforts": list(reg.ui_effort_choices),
        "openrouter_configured": or_configured,
        "presets": presets,
        "recent_runs": list_recent_runs(),
    }


def save_defaults(default_models: list[str], default_synthesizer: str) -> None:
    cfg = council_mod.load_config()
    cfg["default_models"] = default_models
    cfg["default_synthesizer"] = default_synthesizer
    cfg_path = council_mod.DEFAULT_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        os.chmod(cfg_path, 0o600)
    except OSError:
        pass


def run_council_job(
    job: JobState,
    *,
    prompt: str,
    models: list[str],
    synthesizer: str,
    effort: str,
    mode: str = "qa",
    peer_review: bool,
    web: bool,
    no_trace: bool,
    context_paths: list[str],
    uploaded_files: list[dict[str, str]],
) -> None:
    council_script = SCRIPT_DIR / "council.py"
    try:
        cmd = [
            sys.executable,
            "-I",
            str(council_script),
            "--mode", mode if mode in ("qa", "challenge") else "qa",
            "--models", ",".join(models),
            "--synthesizer", synthesizer,
            "--format", "json",
            "--stdin-json",
        ]
        if effort:
            cmd += ["--effort", effort]
        if peer_review:
            cmd.append("--peer-review")
        if web:
            cmd.append("--web")
        if no_trace:
            cmd.append("--no-trace")

        for raw_p in context_paths:
            p = raw_p.strip()
            if p:
                cmd += ["--context", p]

        stdin_payload = json.dumps(
            {"question": prompt, "uploaded_files": uploaded_files},
            ensure_ascii=False,
        )

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=(os.name == "posix"),
        )
        with JOBS_LOCK:
            job.proc = proc

        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None

        try:
            proc.stdin.write(stdin_payload)
            proc.stdin.close()
        except BrokenPipeError:
            pass

        stdout_chunks: list[str] = []

        def drain_stdout() -> None:
            stdout_chunks.append(proc.stdout.read())

        t_out = threading.Thread(target=drain_stdout, daemon=True)
        t_out.start()

        for line in proc.stderr:
            cleaned = line.rstrip("\r\n")
            if cleaned:
                with JOBS_LOCK:
                    job.logs.append(cleaned)

        t_out.join()
        rc = proc.wait()
        stdout_text = "".join(stdout_chunks).strip()

        with JOBS_LOCK:
            was_cancelled = job.status == "cancelled"

        if was_cancelled:
            return

        if rc != 0 and not stdout_text:
            with JOBS_LOCK:
                job.status = "error"
                job.error = f"council exited with code {rc}"
                job.finished_at = time.time()
                _evict_old_jobs()
            return

        try:
            payload = json.loads(stdout_text)
        except json.JSONDecodeError as exc:
            with JOBS_LOCK:
                job.status = "error"
                job.error = f"Failed to parse council output (exit {rc}): {exc}"
                job.finished_at = time.time()
                _evict_old_jobs()
            return

        run_id = str(payload.get("run_id", ""))
        files = payload.get("files") or {}
        html_path = str(files.get("report_html", ""))
        md_path = str(files.get("report_md", ""))
        syn_obj = payload.get("synthesis") or {}
        syn_md = str(syn_obj.get("output", "")) if isinstance(syn_obj, dict) and syn_obj.get("ok") else ""

        with JOBS_LOCK:
            job.run_id = run_id
            job.no_trace = no_trace
            job.report_html_path = html_path
            job.report_md_path = md_path
            if run_id and html_path:
                job.report_html_url = f"/runs/{urllib.parse.quote(run_id)}/report.html"
            elif no_trace:
                job.memory_html = council_mod.build_report_html(payload)
                job.report_html_url = f"/api/jobs/{urllib.parse.quote(job.job_id)}/report.html"
                job.report_html_path = "(in-memory only — not saved to disk)"
            if run_id and md_path:
                job.report_md_url = f"/runs/{urllib.parse.quote(run_id)}/report.md"
            elif no_trace:
                s1 = [council_mod.ModelResult(**r) for r in (payload.get("stage1") or [])]
                pr = [council_mod.ModelResult(**r) for r in (payload.get("peer_reviews") or [])]
                syn_res = council_mod.ModelResult(**syn_obj) if isinstance(syn_obj, dict) and syn_obj else None
                job.memory_md = council_mod.build_report_markdown(
                    run_id=run_id,
                    timestamp=str(payload.get("timestamp", "")),
                    question=str(payload.get("question", "")),
                    mode=str(payload.get("mode", "")),
                    pipeline=str(payload.get("pipeline", "")),
                    synthesizer=str(payload.get("synthesizer", "")),
                    stage1_results=s1,
                    peer_results=pr,
                    synthesis=syn_res,
                    label_map=dict(payload.get("label_map") or {}),
                )
                job.report_md_url = f"/api/jobs/{urllib.parse.quote(job.job_id)}/report.md"
            job.synthesis_md = syn_md
            job.label_map = dict(payload.get("label_map") or {})
            job.display_names = dict(payload.get("display_names") or {})
            job.status = "done" if rc == 0 else "error"
            if rc != 0:
                job.error = f"Council finished with partial failures (exit {rc}); check report."
            job.finished_at = time.time()
            _evict_old_jobs()
    except Exception as exc:  # noqa: BLE001
        with JOBS_LOCK:
            if job.status != "cancelled":
                job.status = "error"
                job.error = str(exc)
                job.finished_at = time.time()
                _evict_old_jobs()


UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Council UI</title>
<style>
  :root {
    color-scheme: light dark;
    --bg: #f6f8fa;
    --card: #ffffff;
    --border: #d0d7de;
    --text: #1f2328;
    --muted: #656d76;
    --accent: #0969da;
    --accent-hover: #0550ae;
    --accent-soft: rgba(9, 105, 218, 0.10);
    --ok: #1a7f37;
    --ok-soft: rgba(26, 127, 55, 0.12);
    --warn: #9a6700;
    --err: #cf222e;
    --err-soft: rgba(207, 34, 46, 0.12);
    --code-bg: #f0f3f6;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0d1117;
      --card: #161b22;
      --border: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --accent-hover: #79c0ff;
      --accent-soft: rgba(88, 166, 255, 0.15);
      --ok: #3fb950;
      --ok-soft: rgba(63, 185, 80, 0.14);
      --warn: #d29922;
      --err: #f85149;
      --err-soft: rgba(248, 81, 73, 0.14);
      --code-bg: #21262d;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }
  .wrap { max-width: 980px; margin: 0 auto; padding: 24px 20px 64px; }
  header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 1.4rem; }
  .subtitle { color: var(--muted); font-size: 0.88rem; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 16px;
  }
  .section-title {
    font-size: 0.9rem;
    font-weight: 600;
    margin: 0 0 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  textarea {
    width: 100%;
    min-height: 130px;
    resize: vertical;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--bg);
    color: var(--text);
    padding: 12px;
    font: inherit;
    font-size: 0.96rem;
    line-height: 1.5;
  }
  textarea:focus, select:focus, input[type="text"]:focus {
    outline: 2px solid var(--accent);
    outline-offset: -1px;
  }
  .preset-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 12px;
  }
  .pill {
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    cursor: pointer;
  }
  .pill:hover { border-color: var(--accent); color: var(--accent); }
  .model-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
    gap: 8px;
    margin-bottom: 12px;
  }
  .model-item {
    display: flex;
    align-items: flex-start;
    gap: 9px;
    padding: 9px 11px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--bg);
    cursor: pointer;
    user-select: none;
  }
  .model-item.selected {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .model-item.unavailable { opacity: 0.55; }
  .model-item input { margin-top: 3px; }
  .model-name { font-weight: 600; font-size: 0.88rem; }
  .model-slug {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.75rem;
    color: var(--muted);
    word-break: break-all;
  }
  .badge {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 600;
    margin-left: 5px;
    background: var(--code-bg);
    color: var(--muted);
  }
  .badge.local { background: var(--ok-soft); color: var(--ok); }
  .row {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 180px;
  }
  .field label { font-size: 0.8rem; color: var(--muted); font-weight: 600; }
  select, input[type="text"] {
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--bg);
    color: var(--text);
    padding: 7px 10px;
    font: inherit;
    font-size: 0.88rem;
  }
  .custom-add {
    display: flex;
    gap: 8px;
    margin-top: 8px;
  }
  .custom-add input { flex: 1; }
  .btn {
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    padding: 8px 14px;
    border-radius: 8px;
    font: inherit;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .btn.primary:hover { background: var(--accent-hover); color: #fff; }
  .btn.danger { color: var(--err); border-color: var(--err); }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .actions {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px solid var(--border);
  }
  .checks { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.88rem; }
  .checks label { display: flex; align-items: center; gap: 5px; cursor: pointer; }
  .log-box {
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.82rem;
    white-space: pre-wrap;
    max-height: 240px;
    overflow-y: auto;
  }
  .report-banner {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    padding: 12px 14px;
    border-radius: 8px;
    background: var(--ok-soft);
    border: 1px solid var(--ok);
    margin-bottom: 12px;
  }
  .report-banner.err {
    background: var(--err-soft);
    border-color: var(--err);
  }
  .report-link {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 8px;
    background: var(--accent);
    color: #fff;
    text-decoration: none;
    font-weight: 600;
    font-size: 0.88rem;
  }
  .report-link.secondary {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
  }
  .synth-preview {
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    white-space: pre-wrap;
    font-size: 0.92rem;
  }
  .recent-list { list-style: none; padding: 0; margin: 0; }
  .recent-list li {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 7px 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.86rem;
  }
  .recent-list li:last-child { border-bottom: none; }
  .recent-q { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
  .recent-meta { color: var(--muted); font-size: 0.78rem; white-space: nowrap; }
  .recent-links a { color: var(--accent); text-decoration: none; margin-left: 10px; font-weight: 500; }
  .recent-links a:hover { text-decoration: underline; }
  .hint { font-size: 0.78rem; color: var(--muted); }
  .ctx-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 2px 8px; border-radius: 999px; font-size: 0.78rem;
    background: var(--code-bg); border: 1px solid var(--border);
  }
  .chip button {
    border: none; background: none; color: var(--muted); cursor: pointer; padding: 0; font-weight: 700;
  }
  .opt-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 10px;
    margin-top: 14px;
  }
  .opt-card {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    padding: 9px 11px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--bg);
    cursor: pointer;
    font-size: 0.85rem;
  }
  .opt-card input { margin-top: 3px; }
  .opt-title { font-weight: 600; }
  .opt-desc { font-size: 0.77rem; color: var(--muted); line-height: 1.4; margin-top: 2px; }
  .warn-note {
    margin-top: 10px;
    padding: 8px 12px;
    border-radius: 8px;
    border: 1px solid var(--warn);
    color: var(--warn);
    font-size: 0.8rem;
  }
  details.guide {
    margin-top: 12px;
    border-top: 1px solid var(--border);
    padding-top: 10px;
  }
  details.guide summary {
    cursor: pointer;
    font-size: 0.83rem;
    font-weight: 600;
    color: var(--accent);
    user-select: none;
  }
  .guide-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 10px;
    font-size: 0.79rem;
  }
  .guide-table th, .guide-table td {
    border: 1px solid var(--border);
    padding: 5px 8px;
    text-align: left;
    vertical-align: top;
  }
  .guide-table th { background: var(--bg); font-weight: 600; }
  .guide-presets {
    margin-top: 8px;
    font-size: 0.78rem;
    color: var(--muted);
    line-height: 1.5;
  }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Multi-Model Council</h1>
      <div class="subtitle">Local CLIs (<code>agy</code>, <code>claude</code>, <code>codex</code>) + OpenRouter · localhost only</div>
    </div>
    <div id="or-status" class="hint"></div>
  </header>

  <section class="card">
    <div class="section-title">
      <span>Prompt</span>
      <span class="hint">Cmd/Ctrl + Enter to run</span>
    </div>
    <textarea id="prompt" placeholder="Ask the council a question..."></textarea>
    <div style="margin-top: 10px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center;">
      <input type="file" id="file-picker" multiple style="font-size: 0.82rem;" />
      <input type="text" id="ctx-paths" placeholder="Optional local context file path(s), comma-separated" style="flex: 1; min-width: 240px;" />
    </div>
    <div id="ctx-chips" class="ctx-chips"></div>
  </section>

  <section class="card">
    <div class="section-title">
      <span>Council Models <span id="selected-count" class="hint"></span></span>
      <button type="button" class="btn" id="save-defaults-btn" style="padding: 4px 10px; font-size: 0.78rem;">Save as default</button>
    </div>
    <div class="preset-row" id="presets"></div>
    <div class="model-grid" id="model-grid"></div>
    <div class="custom-add">
      <input type="text" id="custom-slug" placeholder="Add any OpenRouter model slug, e.g. or:deepseek/deepseek-v4-pro-0813" />
      <button type="button" class="btn" id="add-model-btn">Add model</button>
    </div>
    <details class="guide">
      <summary>Compare models &amp; presets</summary>
      <table class="guide-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Cost</th>
            <th>ZDR</th>
            <th>Big pack</th>
            <th>Japanese</th>
            <th>Best for</th>
          </tr>
        </thead>
        <tbody id="guide-models-body"></tbody>
      </table>
      <div class="guide-presets" id="guide-presets"></div>
    </details>
  </section>

  <section class="card">
    <div class="row">
      <div class="field" style="min-width: 190px;">
        <label for="run-mode">Mode</label>
        <select id="run-mode">
          <option value="qa">Standard Q&amp;A (MoA)</option>
          <option value="challenge">Challenge (structured objections)</option>
        </select>
      </div>
      <div class="field">
        <label for="synthesizer">Synthesizer (Chairman)</label>
        <select id="synthesizer"></select>
      </div>
      <div class="field" style="min-width: 140px;">
        <label for="effort">Reasoning Effort</label>
        <select id="effort">
          <option value="">Default</option>
        </select>
      </div>
    </div>
    <div class="opt-grid">
      <label class="opt-card">
        <input type="checkbox" id="peer-review" />
        <div>
          <div class="opt-title">3-stage peer review</div>
          <div class="opt-desc">Each model anonymously critiques and ranks the others before synthesis (~2× calls &amp; time; best for thorny tradeoffs).</div>
        </div>
      </label>
      <label class="opt-card">
        <input type="checkbox" id="web-search" />
        <div>
          <div class="opt-title">Web search</div>
          <div class="opt-desc">Allows live web lookup in Stage 1 (<code>--web</code> on CLIs, <code>:online</code> on OpenRouter; slower &amp; adds search cost).</div>
        </div>
      </label>
      <label class="opt-card">
        <input type="checkbox" id="no-trace" />
        <div>
          <div class="opt-title">No-trace (ZDR)</div>
          <div class="opt-desc">Nothing saved to disk (report kept in memory only), disables Claude/Codex telemetry, deletes the temp <code>agy</code> chat, and enforces OpenRouter ZDR + deny data collection (fails closed on models without ZDR, e.g. <code>qwen</code> — use <code>glm</code> for budget or <code>qwen-zdr</code> for flagship ZDR Japanese).</div>
        </div>
      </label>
    </div>
    <div id="web-zdr-warn" class="warn-note hidden">
      Note: <strong>Web search</strong> sends search queries to external search backends (e.g. Exa on OpenRouter, provider search on CLIs) outside OpenRouter's ZDR scope — leave it off if your prompt contains sensitive context.
    </div>
    <div class="actions">
      <span id="form-msg" class="hint"></span>
      <div class="row">
        <button type="button" class="btn danger hidden" id="cancel-btn">Cancel</button>
        <button type="button" class="btn primary" id="run-btn">Run Council</button>
      </div>
    </div>
  </section>

  <section class="card hidden" id="status-card">
    <div class="section-title">
      <span id="status-title">Running...</span>
      <span id="elapsed" class="hint"></span>
    </div>
    <div id="report-banner" class="hidden"></div>
    <div id="log-box" class="log-box"></div>
    <div id="synth-preview" class="synth-preview hidden"></div>
  </section>

  <section class="card">
    <div class="section-title">
      <span>Recent Runs</span>
      <button type="button" class="btn" id="refresh-runs-btn" style="padding: 3px 9px; font-size: 0.78rem;">Refresh</button>
    </div>
    <ul id="recent-list" class="recent-list"></ul>
  </section>
</div>

<script>
const CSRF_TOKEN = "__CSRF_TOKEN__";
let CONFIG = null;
let selectedModels = new Set();
let uploadedFiles = [];
let activeJobId = null;
let pollTimer = null;
let startedClientMs = 0;

function esc(s) {
  return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function updateWebZdrWarning() {
  const both = document.getElementById("web-search").checked && document.getElementById("no-trace").checked;
  document.getElementById("web-zdr-warn").classList.toggle("hidden", !both);
}

async function fetchConfig() {
  try {
    const res = await fetch("/api/config");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    CONFIG = await res.json();
    selectedModels = new Set(CONFIG.default_models || []);
    document.getElementById("or-status").textContent = CONFIG.openrouter_configured
      ? "OpenRouter: configured"
      : "OpenRouter: not configured";
    renderPresets();
    renderModels();
    renderGuide();
    renderEfforts();
    renderSynthesizer(CONFIG.default_synthesizer || "claude");
    renderRecent(CONFIG.recent_runs || []);
  } catch (err) {
    document.getElementById("form-msg").textContent = `Failed to load config: ${err.message || err}`;
  }
}

function renderPresets() {
  const el = document.getElementById("presets");
  el.innerHTML = "";
  Object.entries(CONFIG.presets || {}).forEach(([key, p]) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill";
    btn.textContent = p.label;
    btn.onclick = () => {
      selectedModels = new Set(p.models);
      renderModels();
    };
    el.appendChild(btn);
  });
}

function renderModels() {
  const grid = document.getElementById("model-grid");
  grid.innerHTML = "";
  for (const m of CONFIG.models) {
    const checked = selectedModels.has(m.id);
    const label = document.createElement("label");
    label.className = "model-item" + (checked ? " selected" : "") + (!m.available ? " unavailable" : "");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = checked;
    cb.onchange = () => {
      if (cb.checked) selectedModels.add(m.id);
      else selectedModels.delete(m.id);
      label.classList.toggle("selected", cb.checked);
      updateCount();
    };
    const info = document.createElement("div");
    const badgeCls = m.kind === "local" ? "badge local" : "badge";
    const badgeTxt = m.kind === "local" ? "CLI" : "OpenRouter";
    info.innerHTML = `<div class="model-name">${esc(m.id)}<span class="${badgeCls}">${badgeTxt}</span></div>
      <div class="model-slug">${esc(m.slug)}</div>`;
    label.appendChild(cb);
    label.appendChild(info);
    grid.appendChild(label);
  }
  updateCount();
}

function updateCount() {
  document.getElementById("selected-count").textContent = `(${selectedModels.size} selected)`;
}

function renderEfforts() {
  const sel = document.getElementById("effort");
  const prev = sel.value || "";
  sel.innerHTML = '<option value="">Default</option>';
  for (const e of (CONFIG.efforts || [])) {
    const opt = document.createElement("option");
    opt.value = e;
    opt.textContent = e;
    sel.appendChild(opt);
  }
  sel.value = [...sel.options].some(o => o.value === prev) ? prev : "";
}

function renderGuide() {
  const tbody = document.getElementById("guide-models-body");
  const rows = (CONFIG.models || [])
    .filter(m => m.meta && (m.meta.cost || m.meta.best_for))
    .map(m => {
      const meta = m.meta || {};
      const shortPart = meta.short_name ? ` (${esc(meta.short_name)})` : "";
      const zdrHtml = meta.zdr === "No" ? "<strong>No</strong>" : esc(meta.zdr || "—");
      const jpText = meta.japanese || "—";
      const jpHtml = jpText.startsWith("Best") ? `<strong>${esc(jpText)}</strong>` : esc(jpText);
      return `<tr>
        <td><strong>${esc(m.id)}</strong>${shortPart}</td>
        <td>${esc(meta.cost || "—")}</td>
        <td>${zdrHtml}</td>
        <td>${esc(meta.big_pack || "—")}</td>
        <td>${jpHtml}</td>
        <td>${esc(meta.best_for || "—")}</td>
      </tr>`;
    });
  tbody.innerHTML = rows.join("");

  const presetParts = Object.entries(CONFIG.presets || {})
    .filter(([key]) => key !== "default")
    .map(([key, p]) => {
      const desc = p.description ? ` (${esc(p.description)})` : "";
      return `<strong>${esc(p.label)}</strong> [<code>--preset ${esc(key)}</code>]${desc}`;
    });
  document.getElementById("guide-presets").innerHTML =
    `<strong>Presets:</strong> ${presetParts.join(" · ")}.` +
    `<br/><em>*CLI server-side retention follows each provider's account privacy settings; OpenRouter ZDR column reflects live ZDR endpoint support under No-trace.</em>`;
}

function renderSynthesizer(currentVal) {
  const sel = document.getElementById("synthesizer");
  const prev = currentVal || sel.value || "claude";
  sel.innerHTML = "";
  for (const m of CONFIG.models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.id} — ${m.label}`;
    sel.appendChild(opt);
  }
  const noneOpt = document.createElement("option");
  noneOpt.value = "none";
  noneOpt.textContent = "none — skip synthesis (raw answers only)";
  sel.appendChild(noneOpt);
  sel.value = [...sel.options].some(o => o.value === prev) ? prev : "claude";
}

function renderRecent(runs) {
  const ul = document.getElementById("recent-list");
  if (!runs.length) {
    ul.innerHTML = '<li class="hint">No saved runs yet.</li>';
    return;
  }
  ul.innerHTML = runs.map(r => `
    <li>
      <span class="recent-q" title="${esc(r.question)}">${esc(r.question)}</span>
      <span class="recent-meta">${esc(r.timestamp || r.run_id)}</span>
      <span class="recent-links">
        ${r.html_url ? `<a href="${r.html_url}" target="_blank" rel="noopener">HTML</a>` : ""}
        ${r.md_url ? `<a href="${r.md_url}" target="_blank" rel="noopener">MD</a>` : ""}
      </span>
    </li>
  `).join("");
}

function renderUploadedChips() {
  const el = document.getElementById("ctx-chips");
  el.innerHTML = "";
  uploadedFiles.forEach((f, idx) => {
    const span = document.createElement("span");
    span.className = "chip";
    span.innerHTML = `${esc(f.name)} (${Math.max(1, Math.round(f.content.length / 1024))} KB) <button type="button">&times;</button>`;
    span.querySelector("button").onclick = () => {
      uploadedFiles.splice(idx, 1);
      renderUploadedChips();
    };
    el.appendChild(span);
  });
}

document.getElementById("file-picker").addEventListener("change", async (e) => {
  for (const file of e.target.files) {
    const text = await file.text();
    uploadedFiles.push({ name: file.name, content: text });
  }
  e.target.value = "";
  renderUploadedChips();
});

document.getElementById("add-model-btn").onclick = () => {
  const inp = document.getElementById("custom-slug");
  const msg = document.getElementById("form-msg");
  let val = inp.value.trim();
  if (!val) return;
  const existing = CONFIG.models.find(m => m.id.toLowerCase() === val.toLowerCase());
  if (existing) {
    selectedModels.add(existing.id);
    inp.value = "";
    msg.textContent = "";
    renderModels();
    renderSynthesizer();
    return;
  }
  const cleanSlug = val.replace(/^or:/, "");
  if (!cleanSlug.includes("/") || /\\s/.test(cleanSlug)) {
    msg.textContent = "Enter an OpenRouter slug in provider/model format (e.g. or:deepseek/deepseek-v4-pro-0813).";
    return;
  }
  val = "or:" + cleanSlug;
  if (!CONFIG.models.some(m => m.id === val)) {
    CONFIG.models.push({
      id: val,
      label: cleanSlug + " (OpenRouter)",
      kind: "openrouter",
      slug: cleanSlug,
      available: CONFIG.openrouter_configured,
    });
  }
  selectedModels.add(val);
  inp.value = "";
  msg.textContent = "";
  renderModels();
  renderSynthesizer();
};

document.getElementById("save-defaults-btn").onclick = async () => {
  const models = CONFIG.models.map(m => m.id).filter(id => selectedModels.has(id));
  const msg = document.getElementById("form-msg");
  if (!models.length) {
    msg.textContent = "Select at least one model first.";
    return;
  }
  const synthesizer = document.getElementById("synthesizer").value;
  try {
    const res = await fetch("/api/defaults", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Council-Token": CSRF_TOKEN },
      body: JSON.stringify({ default_models: models, default_synthesizer: synthesizer }),
    });
    const data = await res.json();
    msg.textContent = res.ok
      ? "Saved defaults to ~/.config/council/config.json"
      : (data.error || "Failed to save defaults");
    if (res.ok) {
      CONFIG.presets.default = { label: `Default (${models.length})`, models };
      renderPresets();
    }
  } catch (err) {
    msg.textContent = `Failed to save defaults: ${err.message || err}`;
  }
};

document.getElementById("refresh-runs-btn").onclick = async () => {
  try {
    const res = await fetch("/api/runs");
    if (res.ok) renderRecent(await res.json());
  } catch (_) {}
};

async function startRun() {
  const prompt = document.getElementById("prompt").value.trim();
  const models = CONFIG.models.map(m => m.id).filter(id => selectedModels.has(id));
  const msg = document.getElementById("form-msg");
  if (!prompt) { msg.textContent = "Enter a prompt first."; return; }
  if (!models.length) { msg.textContent = "Select at least one model."; return; }
  msg.textContent = "";

  const ctxRaw = document.getElementById("ctx-paths").value.trim();
  const context_paths = ctxRaw ? ctxRaw.split(",").map(s => s.trim()).filter(Boolean) : [];

  const body = {
    prompt,
    models,
    mode: document.getElementById("run-mode").value,
    synthesizer: document.getElementById("synthesizer").value,
    effort: document.getElementById("effort").value,
    peer_review: document.getElementById("peer-review").checked,
    web: document.getElementById("web-search").checked,
    no_trace: document.getElementById("no-trace").checked,
    context_paths,
    uploaded_files: uploadedFiles,
  };

  document.getElementById("run-btn").disabled = true;
  document.getElementById("cancel-btn").classList.remove("hidden");
  const statusCard = document.getElementById("status-card");
  statusCard.classList.remove("hidden");
  document.getElementById("status-title").textContent = `Running (${models.join(", ")})...`;
  document.getElementById("report-banner").className = "hidden";
  document.getElementById("report-banner").innerHTML = "";
  document.getElementById("synth-preview").classList.add("hidden");
  document.getElementById("synth-preview").textContent = "";
  document.getElementById("log-box").textContent = "Starting council...";
  startedClientMs = Date.now();

  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Council-Token": CSRF_TOKEN },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    activeJobId = data.job_id;
    if (pollTimer) clearTimeout(pollTimer);
    pollJob();
  } catch (err) {
    document.getElementById("run-btn").disabled = false;
    document.getElementById("cancel-btn").classList.add("hidden");
    document.getElementById("status-title").textContent = "Error";
    document.getElementById("log-box").textContent = `Failed to start run: ${err.message || err}`;
  }
}

async function clearNoTraceJob(jobId) {
  try {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/clear`, {
      method: "POST",
      headers: { "X-Council-Token": CSRF_TOKEN },
    });
    if (res.ok) {
      const banner = document.getElementById("report-banner");
      banner.className = "report-banner";
      banner.innerHTML = `<strong>Cleared in-memory no-trace report from RAM.</strong>`;
      document.getElementById("synth-preview").classList.add("hidden");
      document.getElementById("synth-preview").textContent = "";
    }
  } catch (_) {}
}

async function pollJob() {
  if (!activeJobId) return;
  const elapsed = ((Date.now() - startedClientMs) / 1000).toFixed(0);
  document.getElementById("elapsed").textContent = `${elapsed}s elapsed`;
  let job;
  try {
    const res = await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}`);
    if (!res.ok) {
      if (res.status === 404) {
        activeJobId = null;
        document.getElementById("run-btn").disabled = false;
        document.getElementById("cancel-btn").classList.add("hidden");
        document.getElementById("status-title").textContent = "Job no longer available";
        return;
      }
      throw new Error(`HTTP ${res.status}`);
    }
    job = await res.json();
  } catch (err) {
    // Transient network error or server restart — retry shortly
    pollTimer = setTimeout(pollJob, 1500);
    return;
  }

  const logBox = document.getElementById("log-box");
  if (job.logs && job.logs.length) {
    logBox.textContent = job.logs.join("\\n");
    logBox.scrollTop = logBox.scrollHeight;
  }
  if (job.status === "running") {
    pollTimer = setTimeout(pollJob, 1000);
    return;
  }

  pollTimer = null;
  const finishedJobId = activeJobId;
  activeJobId = null;
  document.getElementById("run-btn").disabled = false;
  document.getElementById("cancel-btn").classList.add("hidden");

  const banner = document.getElementById("report-banner");
  const clearBtn = job.no_trace && (job.report_html_url || job.report_md_url)
    ? `<button type="button" class="btn" id="clear-mem-btn" style="padding: 5px 10px; font-size: 0.8rem;">Clear from RAM</button>`
    : "";
  if (job.status === "done") {
    document.getElementById("status-title").textContent = "Done";
    banner.className = "report-banner";
    banner.innerHTML = `
      <strong>Report ready:</strong>
      ${job.report_html_url ? `<a class="report-link" href="${job.report_html_url}" target="_blank" rel="noopener">Open Tabbed HTML Report</a>` : ""}
      ${job.report_md_url ? `<a class="report-link secondary" href="${job.report_md_url}" target="_blank" rel="noopener">Open Markdown Report</a>` : ""}
      ${clearBtn}
      <span class="hint">${esc(job.report_html_path || "")}</span>
    `;
  } else {
    document.getElementById("status-title").textContent = job.status === "cancelled" ? "Cancelled" : "Finished with error";
    banner.className = "report-banner err";
    banner.innerHTML = `
      <strong>${esc(job.error || job.status)}</strong>
      ${job.report_html_url ? `<a class="report-link" href="${job.report_html_url}" target="_blank" rel="noopener">Open Partial HTML</a>` : ""}
      ${job.report_md_url ? `<a class="report-link secondary" href="${job.report_md_url}" target="_blank" rel="noopener">Open Partial MD</a>` : ""}
      ${clearBtn}
    `;
  }
  const clearEl = document.getElementById("clear-mem-btn");
  if (clearEl) clearEl.onclick = () => clearNoTraceJob(finishedJobId);

  if (job.synthesis_md) {
    const keyParts = Object.entries(job.label_map || {})
      .map(([k, m]) => `${k} = ${(job.display_names && job.display_names[m]) || m}`);
    const preview = document.getElementById("synth-preview");
    preview.textContent = (keyParts.length ? `Anonymized Key: ${keyParts.join(" · ")}\\n\\n` : "") + job.synthesis_md;
    preview.classList.remove("hidden");
  }

  try {
    const runsRes = await fetch("/api/runs");
    if (runsRes.ok) renderRecent(await runsRes.json());
  } catch (_) {}
}

document.getElementById("run-btn").onclick = startRun;
document.getElementById("run-mode").addEventListener("change", () => {
  const isChallenge = document.getElementById("run-mode").value === "challenge";
  const syn = document.getElementById("synthesizer");
  const pr = document.getElementById("peer-review");
  if (isChallenge) {
    syn.value = "none";
    pr.checked = false;
    pr.disabled = true;
  } else {
    if (syn.value === "none" && CONFIG && CONFIG.default_synthesizer) {
      syn.value = CONFIG.default_synthesizer;
    }
    pr.disabled = false;
  }
});
document.getElementById("web-search").addEventListener("change", updateWebZdrWarning);
document.getElementById("no-trace").addEventListener("change", updateWebZdrWarning);
document.getElementById("cancel-btn").onclick = async () => {
  if (!activeJobId) return;
  try {
    await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/cancel`, {
      method: "POST",
      headers: { "X-Council-Token": CSRF_TOKEN },
    });
  } catch (_) {}
  if (pollTimer) clearTimeout(pollTimer);
  pollJob();
};
document.getElementById("prompt").addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    if (!document.getElementById("run-btn").disabled) startRun();
  }
});

fetchConfig();
</script>
</body>
</html>
"""


class CouncilUIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        # Keep terminal quiet unless there's an error
        return

    def _send_json(self, data: object, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, raw: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > 20 * 1024 * 1024:
            raise ValueError("invalid request body size")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _is_valid_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        port = self.server.server_address[1]
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _check_csrf(self) -> bool:
        if not self._is_valid_host():
            self._send_json({"error": "invalid Host header"}, HTTPStatus.FORBIDDEN)
            return False
        origin = (self.headers.get("Origin") or "").strip().lower()
        port = self.server.server_address[1]
        if origin and origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
            self._send_json({"error": "cross-origin request blocked"}, HTTPStatus.FORBIDDEN)
            return False
        token = (self.headers.get("X-Council-Token") or "").strip()
        if not secrets.compare_digest(token, UI_CSRF_TOKEN):
            self._send_json({"error": "invalid or missing CSRF token"}, HTTPStatus.FORBIDDEN)
            return False
        return True

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_valid_host():
            self._send_json({"error": "invalid Host header"}, HTTPStatus.FORBIDDEN)
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            page = UI_HTML.replace("__CSRF_TOKEN__", UI_CSRF_TOKEN)
            self._send_bytes(page.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/config":
            self._send_json(build_config_payload())
            return
        if path == "/api/runs":
            self._send_json(list_recent_runs())
            return
        if path.startswith("/api/jobs/"):
            rest = urllib.parse.unquote(path[len("/api/jobs/"):]).strip("/")
            parts = rest.split("/", 1)
            job_id = parts[0]
            sub = parts[1] if len(parts) > 1 else ""
            html_bytes: bytes | None = None
            md_bytes: bytes | None = None
            snap: dict[str, object] | None = None
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is None:
                    job_found = False
                else:
                    job_found = True
                    if sub == "report.html":
                        if job.memory_html:
                            html_bytes = job.memory_html.encode("utf-8")
                    elif sub == "report.md":
                        if job.memory_md:
                            md_bytes = job.memory_md.encode("utf-8")
                    else:
                        snap = {
                            "job_id": job.job_id,
                            "status": job.status,
                            "logs": list(job.logs),
                            "run_id": job.run_id,
                            "no_trace": job.no_trace,
                            "report_html_url": job.report_html_url,
                            "report_md_url": job.report_md_url,
                            "report_html_path": job.report_html_path,
                            "report_md_path": job.report_md_path,
                            "synthesis_md": job.synthesis_md,
                            "label_map": dict(job.label_map),
                            "display_names": dict(job.display_names),
                            "error": job.error,
                        }
            if not job_found:
                self._send_json({"error": "job not found"}, HTTPStatus.NOT_FOUND)
                return
            if sub == "report.html":
                if html_bytes is None:
                    self._send_json({"error": "in-memory HTML not available"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(html_bytes, "text/html; charset=utf-8")
                return
            if sub == "report.md":
                if md_bytes is None:
                    self._send_json({"error": "in-memory Markdown not available"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(md_bytes, "text/plain; charset=utf-8")
                return
            self._send_json(snap)
            return
        if path.startswith("/runs/"):
            rel = urllib.parse.unquote(path[len("/runs/"):])
            runs_root = council_mod.DEFAULT_RUNS_DIR.resolve()
            target = (runs_root / rel).resolve()
            if runs_root not in target.parents or not target.is_file():
                self._send_json({"error": "file not found"}, HTTPStatus.NOT_FOUND)
                return
            ctype, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".md":
                ctype = "text/plain; charset=utf-8"
            elif target.suffix == ".html":
                ctype = "text/html; charset=utf-8"
            elif not ctype:
                ctype = "application/octet-stream"
            raw_bytes = target.read_bytes()
            if target.name == "report.html":
                html_text = raw_bytes.decode("utf-8", errors="replace")
                token_tag = f"<script>window.__COUNCIL_TOKEN__ = {json.dumps(UI_CSRF_TOKEN)};</script>\n"
                if "<script>" in html_text:
                    html_text = html_text.replace("<script>", token_tag + "<script>", 1)
                raw_bytes = html_text.encode("utf-8")
            self._send_bytes(raw_bytes, ctype)
            return

        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_csrf():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/defaults":
            try:
                body = self._read_json()
                models = [str(m).strip() for m in (body.get("default_models") or []) if str(m).strip()]
                syn = str(body.get("default_synthesizer", "claude")).strip() or "claude"
                if not models:
                    self._send_json({"error": "default_models cannot be empty"}, HTTPStatus.BAD_REQUEST)
                    return
                save_defaults(models, syn)
                self._send_json({"ok": True})
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/run":
            try:
                body = self._read_json()
                prompt = str(body.get("prompt", "")).strip()
                models = [str(m).strip() for m in (body.get("models") or []) if str(m).strip()]
                mode = str(body.get("mode", "qa")).strip().lower()
                if mode not in ("qa", "challenge"):
                    mode = "qa"
                synthesizer = str(body.get("synthesizer", "none" if mode == "challenge" else "claude")).strip() or ("none" if mode == "challenge" else "claude")
                effort = str(body.get("effort", "")).strip()
                peer_review = False if mode == "challenge" else bool(body.get("peer_review", False))
                web = bool(body.get("web", False))
                no_trace = bool(body.get("no_trace", False))
                context_paths = [str(p) for p in (body.get("context_paths") or [])]
                uploaded_files = [f for f in (body.get("uploaded_files") or []) if isinstance(f, dict)]
                if not prompt:
                    self._send_json({"error": "prompt is required"}, HTTPStatus.BAD_REQUEST)
                    return
                if not models:
                    self._send_json({"error": "select at least one model"}, HTTPStatus.BAD_REQUEST)
                    return
                job_id = uuid.uuid4().hex[:12]
                job = JobState(job_id=job_id, no_trace=no_trace)
                with JOBS_LOCK:
                    JOBS[job_id] = job
                t = threading.Thread(
                    target=run_council_job,
                    args=(job,),
                    kwargs={
                        "prompt": prompt,
                        "models": models,
                        "mode": mode,
                        "synthesizer": synthesizer,
                        "effort": effort,
                        "peer_review": peer_review,
                        "web": web,
                        "no_trace": no_trace,
                        "context_paths": context_paths,
                        "uploaded_files": uploaded_files,
                    },
                    daemon=True,
                )
                t.start()
                self._send_json({"job_id": job_id}, HTTPStatus.ACCEPTED)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path.startswith("/api/runs/") and path.endswith("/verdicts"):
            run_id = urllib.parse.unquote(path[len("/api/runs/"):-len("/verdicts")]).strip("/")
            try:
                body = self._read_json()
                verdicts_raw = body.get("verdicts", body)
                runs_root = council_mod.DEFAULT_RUNS_DIR.resolve()
                target = (runs_root / run_id).resolve()
                if runs_root not in target.parents or not target.is_dir():
                    self._send_json({"error": "run not found"}, HTTPStatus.NOT_FOUND)
                    return
                saved = council_mod.update_run_verdicts(target, verdicts_raw)
                self._send_json({"ok": True, "verdicts": saved})
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            job_id = urllib.parse.unquote(path[len("/api/jobs/"):-len("/cancel")]).strip("/")
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is None:
                    self._send_json({"error": "job not found"}, HTTPStatus.NOT_FOUND)
                    return
                job.status = "cancelled"
                job.error = "Cancelled by user"
                job.finished_at = time.time()
                proc = job.proc
                _evict_old_jobs()
            if proc is not None:
                _terminate_proc_group(proc)
            self._send_json({"ok": True})
            return

        if path.startswith("/api/jobs/") and path.endswith("/clear"):
            job_id = urllib.parse.unquote(path[len("/api/jobs/"):-len("/clear")]).strip("/")
            with JOBS_LOCK:
                job = JOBS.pop(job_id, None)
            if job is None:
                self._send_json({"error": "job not found"}, HTTPStatus.NOT_FOUND)
                return
            job.memory_html = ""
            job.memory_md = ""
            job.synthesis_md = ""
            job.logs.clear()
            self._send_json({"ok": True})
            return

        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)


class _CouncilHTTPServer(ThreadingHTTPServer):
    daemon_threads = True


def find_free_port(preferred: int = 8765) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 0


def serve_ui(port: int = 8765, open_browser: bool = True) -> None:
    chosen = find_free_port(port) if port == 8765 else port
    server = _CouncilHTTPServer(("127.0.0.1", chosen), CouncilUIHandler)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"Council UI running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped Council UI.")
    finally:
        server.server_close()


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    serve_ui(port=p)
