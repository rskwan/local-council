#!/usr/bin/env python3
"""Multi-model Council CLI: ask local CLIs (`agy`, `claude`, `codex`) plus optional
OpenRouter API models (`deepseek`, `grok`, `kimi`, `qwen`, `glm`, or any `or:<slug>`)
a question in parallel, inspect every individual answer, and synthesize a unified verdict.

Default pipeline: 2-stage Mixture-of-Agents (MoA)
  1. Stage 1 (parallel, blind): all models answer independently.
  2. Stage 2 (synthesis): a Chairman synthesizes anonymized, shuffled responses
     (`Response A`, `Response B`, ...) into consensus, disagreements,
     unique insights, and a clear final answer.

Optional 3-stage LLM Council (`--peer-review`):
  Adds an anonymized peer-review round between Stage 1 and synthesis where each
  model critiques the other models' responses without knowing vendor identities.

Model defaults:
  - Without OPENROUTER_API_KEY: `agy,claude,codex` (3 local CLIs, $0 extra API cost).
  - With OPENROUTER_API_KEY (or ~/.config/council/config.json):
    `agy,claude,codex,deepseek,kimi` (5 models — 3 free local CLIs + 2 OpenRouter models).
  - Presets: `--preset 3`, `--preset 5`, `--preset fast`, `--preset asia`, `--preset jp-zdr`.

Examples:
  council "Postgres JSONB vs normalized tables for user settings?"
  council --preset 5 "Should I take role A or role B?"
  council --models agy,claude,codex,deepseek,kimi --context brief.md "Review this plan"
  council --models agy,claude,or:deepseek/deepseek-v4.1-flash "Quick comparison"
  council --peer-review "Design a rate limiter for a multi-tenant API"
  council --workspace --preset 3 "Where are the main architectural risks in this repo?"
  council --or-models deepseek
  council --check
  council --list
  council --show latest --open
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
import datetime as dt
import html as html_lib
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True

LOCAL_MODELS = ("agy", "claude", "codex")
DEFAULT_OR_ALIASES = {
    "deepseek": "deepseek/deepseek-v4.1-flash-1214",
    "grok": "x-ai/grok-4.7",
    "kimi": "moonshotai/kimi-k3.2-flash",
    "qwen": "qwen/qwen4-max",
    "qwen-zdr": "qwen/qwen3.8-2.4t-a95b",
    "glm": "z-ai/glm-5.3",
    "mistral": "mistralai/mistral-5-flash",
}
PRESETS = {
    "3": ("agy", "claude", "codex"),
    "5": ("agy", "claude", "codex", "deepseek", "kimi"),
    "fast": ("agy", "claude", "deepseek", "kimi", "mistral"),
    "asia": ("agy", "claude", "codex", "deepseek", "qwen"),
    "jp-zdr": ("agy", "claude", "codex", "qwen-zdr", "kimi"),
}
BASE_MODEL_DISPLAY = {
    "agy": "Gemini (agy)",
    "claude": "Claude (claude)",
    "codex": "Codex (codex)",
    "deepseek": "DeepSeek (OpenRouter)",
    "grok": "Grok (OpenRouter)",
    "kimi": "Kimi (OpenRouter)",
    "qwen": "Qwen4 Max (OpenRouter)",
    "qwen-zdr": "Qwen3.8 2.4T (OpenRouter)",
    "glm": "GLM (OpenRouter)",
    "mistral": "Mistral (OpenRouter)",
}
CODEX_EFFORT_MAP = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}
OR_EFFORT_MAP = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
DEFAULT_RUNS_DIR = Path.home() / ".local" / "share" / "council" / "runs"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "council" / "config.json"


@dataclass
class ModelResult:
    model: str
    display_name: str
    label: str = ""
    ok: bool = False
    output: str = ""
    error: str = ""
    elapsed_sec: float = 0.0
    cli_model: str = "default"
    cost_usd: float | None = None


def load_config() -> dict[str, object]:
    try:
        if not DEFAULT_CONFIG_PATH.exists():
            return {}
        data = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def get_openrouter_key(cfg: dict[str, object] | None = None) -> str | None:
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        return env_key
    cfg = load_config() if cfg is None else cfg
    cfg_key = str(cfg.get("openrouter_api_key", "") or "").strip()
    return cfg_key or None


def get_or_aliases(cfg: dict[str, object] | None = None) -> dict[str, str]:
    aliases = dict(DEFAULT_OR_ALIASES)
    cfg = load_config() if cfg is None else cfg
    cfg_aliases = cfg.get("aliases")
    if isinstance(cfg_aliases, dict):
        for k, v in cfg_aliases.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                aliases[k.strip().lower()] = v.strip()
    for alias in tuple(aliases.keys()):
        env_key = f"COUNCIL_{alias.upper().replace('-', '_')}_MODEL"
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            aliases[alias] = env_val
    return aliases


def is_openrouter_model(who: str, aliases: dict[str, str] | None = None) -> bool:
    if who in LOCAL_MODELS:
        return False
    aliases = get_or_aliases() if aliases is None else aliases
    return who in aliases or who.startswith("or:") or "/" in who


def resolve_or_slug(who: str, args: argparse.Namespace | None = None, aliases: dict[str, str] | None = None) -> str:
    aliases = get_or_aliases() if aliases is None else aliases
    if args is not None and who in DEFAULT_OR_ALIASES:
        override = getattr(args, f"{who.replace('-', '_')}_model", None)
        if override:
            return str(override).strip()
    if who in aliases:
        return aliases[who]
    if who.startswith("or:"):
        return who[3:].strip()
    return who.strip()


def display_name_for(who: str) -> str:
    if who in BASE_MODEL_DISPLAY:
        return BASE_MODEL_DISPLAY[who]
    if who.startswith("or:"):
        return f"{who[3:]} (OpenRouter)"
    if "/" in who:
        return f"{who} (OpenRouter)"
    return who


def model_file_stem(who: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", who.strip()).strip("-")
    return cleaned or "model"


def eprint(*args: object, **kwargs: object) -> None:
    print(*args, file=sys.stderr, **kwargs)


def find_bin(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / name,
        Path("/opt/homebrew/bin") / name,
        Path("/usr/local/bin") / name,
    ):
        try:
            if candidate.is_symlink() or candidate.exists():
                return str(candidate)
        except OSError:
            continue
    return None


def slugify(text: str, max_len: int = 44) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    if not cleaned:
        return "question"
    return cleaned[:max_len].rstrip("-") or "question"


def _fence_for(content: str) -> str:
    runs = re.findall(r"`+", content)
    max_ticks = max((len(r) for r in runs), default=0)
    return "`" * max(3, max_ticks + 1)


def format_context_block(entries: list[tuple[str, str]]) -> str:
    if not entries:
        return ""
    blocks: list[str] = []
    for label, content in entries:
        body = content.rstrip()
        fence = _fence_for(body)
        blocks.append(f"### File: `{label}`\n\n{fence}\n{body}\n{fence}")
    return "\n\n## Attached Context Files\n\n" + "\n\n".join(blocks) + "\n"


def read_context_files(paths: list[str], inline_files: list[tuple[str, str]] | None = None) -> str:
    entries: list[tuple[str, str]] = []
    for raw_path in paths:
        p = Path(raw_path).expanduser().resolve()
        if not p.exists():
            sys.exit(f"error: context file not found: {raw_path}")
        if p.is_dir():
            sys.exit(f"error: context path is a directory (use --dir / --workspace instead): {raw_path}")
        try:
            content = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            sys.exit(f"error: context file is not valid UTF-8 text: {raw_path}")
        entries.append((raw_path, content))
    if inline_files:
        entries.extend(inline_files)
    return format_context_block(entries)


def run_claude(
    prompt: str,
    cwd: Path,
    *,
    model: str | None = None,
    effort: str | None = None,
    workspace: bool = False,
    web: bool = False,
    no_trace: bool = False,
    timeout: int = 300,
) -> str:
    claude_bin = find_bin("claude")
    if not claude_bin:
        raise RuntimeError("`claude` CLI not found on PATH or in ~/.local/bin")

    tools_list: list[str] = []
    if workspace:
        tools_list += ["Read", "Glob", "Grep"]
    if web:
        tools_list += ["WebSearch", "WebFetch"]
    tools_str = ",".join(tools_list)

    cmd = [
        claude_bin,
        "-p",
        "--safe-mode",
        "--restricted",
        "--tools", tools_str,
        "--permission-mode", "dontAsk",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--no-chrome",
        "--disable-slash-commands",
        "--output-format", "text",
    ]
    if tools_str:
        cmd += ["--allowedTools", tools_str]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]

    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    if no_trace:
        env["DISABLE_TELEMETRY"] = "1"
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        env["DISABLE_ERROR_REPORTING"] = "1"
    proc = subprocess.run(
        cmd,
        input=prompt,
        text=True,
        capture_output=True,
        cwd=str(cwd),
        env=env,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"claude exited with code {proc.returncode}: {err[-1200:]}")
    out = proc.stdout.strip()
    if not out:
        raise RuntimeError("claude returned empty output")
    return out


def _cleanup_agy_conversation(agy_bin: str, conv_id: str) -> None:
    if not conv_id:
        return
    try:
        subprocess.run(
            [agy_bin, "conversations", "clean", "--yes", conv_id],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except Exception:  # noqa: BLE001
        pass


def _extract_agy_json(raw_out: str) -> tuple[str, str]:
    """Extract (conversation_id, response) from agy --output-format json output,
    tolerating leading/trailing non-JSON log lines so no-trace cleanup still runs."""
    conv_id = ""
    resp_text = ""
    try:
        parsed = json.loads(raw_out)
    except json.JSONDecodeError:
        parsed = None
        # Try scanning backwards for a JSON object line (e.g. if CLI printed warnings first)
        for line in reversed(raw_out.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    break
                except json.JSONDecodeError:
                    continue
    if isinstance(parsed, dict):
        conv_id = str(parsed.get("conversation_id", "") or "").strip()
        resp_text = str(parsed.get("response", "") or "").strip()
    if not conv_id:
        m = re.search(r'"conversation_id"\s*:\s*"([^"]+)"', raw_out)
        if m:
            conv_id = m.group(1).strip()
    return conv_id, resp_text


def run_agy(
    prompt: str,
    cwd: Path,
    *,
    model: str | None = None,
    effort: str | None = None,
    workspace: bool = False,
    web: bool = False,
    no_trace: bool = False,
    timeout: int = 300,
) -> str:
    del workspace, web  # Controlled via cwd isolation + prompt instructions for agy
    agy_bin = find_bin("agy")
    if not agy_bin:
        raise RuntimeError("`agy` CLI not found on PATH or in ~/.local/bin")

    cmd = [
        agy_bin,
        "--mode", "plan",
        "--sandbox",
        "--disable-slash-commands",
        "--output-format", "json" if no_trace else "text",
        "--print-timeout", f"{timeout}s",
    ]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    cmd += ["-p", prompt]

    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    conv_id = ""
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            cwd=str(cwd),
            env=env,
            timeout=timeout + 15,
        )
        raw_out = proc.stdout.strip()
        if no_trace and raw_out:
            conv_id, resp_text = _extract_agy_json(raw_out)
            if proc.returncode == 0 and resp_text:
                return resp_text
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"agy exited with code {proc.returncode}: {err[-1200:]}")
        if not raw_out:
            tail = (proc.stderr or "").strip()[-1200:]
            raise RuntimeError(f"agy returned empty stdout. stderr: {tail}")
        return raw_out
    finally:
        if no_trace and conv_id:
            _cleanup_agy_conversation(agy_bin, conv_id)


def run_codex(
    prompt: str,
    cwd: Path,
    *,
    model: str | None = None,
    effort: str | None = None,
    workspace: bool = False,
    web: bool = False,
    no_trace: bool = False,
    timeout: int = 300,
) -> str:
    codex_bin = find_bin("codex")
    if not codex_bin:
        raise RuntimeError("`codex` CLI not found on PATH or in ~/.local/bin")

    if workspace:
        exec_note = (
            "Execution note: You are in `--sandbox read-only`. You may use read-only shell commands "
            "(e.g. `rg`, `cat`, `sed`, `ls`, `wc`) to inspect files in the working directory; "
            "never modify files or read outside the working directory.\n\n"
        )
    else:
        exec_note = (
            "Execution note: Answer directly from your knowledge (and web search only if enabled). "
            "Do NOT run shell commands or inspect local files.\n\n"
        )

    with tempfile.TemporaryDirectory(prefix="council-codex-out-") as out_dir:
        out_file = Path(out_dir) / "last-message.md"
        cmd = [
            codex_bin,
            "exec",
            "--sandbox", "read-only",
            "--ephemeral",
            "--no-read-memories",
            "--no-subagents",
            "--ignore-user-config",
            "--ignore-rules",
            "--web-search", "live" if web else "disabled",
            "--skip-git-repo-check",
            "--color", "never",
            "-C", str(cwd),
            "-o", str(out_file),
        ]
        if no_trace:
            cmd += [
                "-c", "analytics.enabled=false",
                "-c", "feedback.enabled=false",
                "-c", 'history.persistence="none"',
            ]
        if model:
            cmd += ["--model", model]
        if effort:
            cmd += ["--effort", CODEX_EFFORT_MAP.get(effort, effort)]
        cmd.append("-")

        env = os.environ.copy()
        env["NO_COLOR"] = "1"
        proc = subprocess.run(
            cmd,
            input=exec_note + prompt,
            text=True,
            capture_output=True,
            cwd=str(cwd),
            env=env,
            timeout=timeout,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"codex exited with code {proc.returncode}: {err[-1200:]}")
        if out_file.exists():
            text = out_file.read_text(encoding="utf-8").strip()
            if text:
                return text
        out = proc.stdout.strip()
        if not out:
            raise RuntimeError("codex returned empty output")
        return out


def _extract_or_content(data: dict[str, object]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"OpenRouter returned no choices: {json.dumps(data)[:500]}")
    first = choices[0]
    if not isinstance(first, dict):
        raise RuntimeError("OpenRouter returned malformed choice")
    if first.get("error"):
        raise RuntimeError(f"OpenRouter choice error: {first['error']}")
    msg = first.get("message")
    if not isinstance(msg, dict):
        raise RuntimeError("OpenRouter returned malformed message")
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                parts.append(blk["text"])
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(parts).strip()
    return ""


def _post_openrouter(api_key: str, body: dict[str, object], timeout: int) -> dict[str, object]:
    req = urllib.request.Request(
        OPENROUTER_API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://local.council.cli",
            "X-Title": "Council CLI",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError("OpenRouter returned non-object JSON")
    if "error" in parsed and parsed["error"]:
        raise RuntimeError(f"OpenRouter API error: {parsed['error']}")
    return parsed


def _format_or_http_error(err: urllib.error.HTTPError, slug: str, no_trace: bool) -> RuntimeError:
    body = err.read().decode("utf-8", errors="replace")[:1000]
    if no_trace and err.code == 404:
        return RuntimeError(
            f"OpenRouter HTTP 404 ({slug}): no ZDR / data-collection-deny endpoint available under --no-trace ({body})"
        )
    return RuntimeError(f"OpenRouter HTTP {err.code} ({slug}): {body}")


def run_openrouter(
    prompt: str,
    *,
    model_slug: str,
    effort: str | None = None,
    web: bool = False,
    no_trace: bool = False,
    timeout: int = 300,
    api_key: str | None = None,
) -> tuple[str, float | None]:
    key = api_key or get_openrouter_key()
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY not set (export OPENROUTER_API_KEY or set openrouter_api_key in ~/.config/council/config.json)"
        )

    effective_slug = model_slug
    if web and not effective_slug.endswith(":online"):
        effective_slug = f"{effective_slug}:online"

    body: dict[str, object] = {
        "model": effective_slug,
        "messages": [{"role": "user", "content": prompt}],
    }
    if effort:
        body["reasoning"] = {"effort": OR_EFFORT_MAP.get(effort, effort)}
    if no_trace:
        # Enforce Zero Data Retention + deny data-collecting endpoints; fail closed if none exist.
        body["provider"] = {
            "data_collection": "deny",
            "zdr": True,
            "allow_fallbacks": False,
        }

    try:
        data = _post_openrouter(key, body, timeout)
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")[:1000]
        # Some OpenRouter endpoints reject the optional `reasoning` field with HTTP 400; retry cleanly once without it.
        if err.code == 400 and "reasoning" in body and "reasoning" in err_body.lower():
            body.pop("reasoning", None)
            try:
                data = _post_openrouter(key, body, timeout)
            except urllib.error.HTTPError as retry_err:
                raise _format_or_http_error(retry_err, effective_slug, no_trace) from retry_err
            except TimeoutError as retry_to:
                raise RuntimeError(f"Timed out after {timeout}s ({effective_slug})") from retry_to
            except urllib.error.URLError as retry_url:
                raise RuntimeError(f"OpenRouter network error ({effective_slug}): {retry_url.reason}") from retry_url
        else:
            if no_trace and err.code == 404:
                raise RuntimeError(
                    f"OpenRouter HTTP 404 ({effective_slug}): no ZDR / data-collection-deny endpoint available under --no-trace ({err_body})"
                ) from err
            raise RuntimeError(f"OpenRouter HTTP {err.code} ({effective_slug}): {err_body}") from err
    except TimeoutError as err:
        raise RuntimeError(f"Timed out after {timeout}s ({effective_slug})") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"OpenRouter network error ({effective_slug}): {err.reason}") from err

    text = _extract_or_content(data)
    if not text:
        raise RuntimeError(f"OpenRouter returned empty content ({effective_slug})")

    cost_usd: float | None = None
    usage = data.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
        cost_usd = float(usage["cost"])
    return text, cost_usd


def invoke_cli(
    who: str,
    prompt: str,
    cwd: Path,
    args: argparse.Namespace,
    *,
    allow_workspace: bool,
    allow_web: bool,
    aliases: dict[str, str] | None = None,
    api_key: str | None = None,
) -> ModelResult:
    t0 = time.monotonic()
    no_trace = bool(getattr(args, "no_trace", False))
    resolved_aliases = get_or_aliases() if aliases is None else aliases
    dname = display_name_for(who)
    is_or = is_openrouter_model(who, resolved_aliases)
    if is_or:
        slug = resolve_or_slug(who, args, resolved_aliases)
        cli_model = f"{slug}:online" if (allow_web and not slug.endswith(":online")) else slug
    else:
        slug = ""
        cli_model = getattr(args, f"{who}_model", None) or "default"

    cost_usd: float | None = None
    try:
        if who == "claude":
            out = run_claude(
                prompt,
                cwd,
                model=getattr(args, "claude_model", None),
                effort=args.effort,
                workspace=allow_workspace,
                web=allow_web,
                no_trace=no_trace,
                timeout=args.timeout,
            )
        elif who == "agy":
            out = run_agy(
                prompt,
                cwd,
                model=getattr(args, "agy_model", None),
                effort=args.effort,
                workspace=allow_workspace,
                web=allow_web,
                no_trace=no_trace,
                timeout=args.timeout,
            )
        elif who == "codex":
            out = run_codex(
                prompt,
                cwd,
                model=getattr(args, "codex_model", None),
                effort=args.effort,
                workspace=allow_workspace,
                web=allow_web,
                no_trace=no_trace,
                timeout=args.timeout,
            )
        elif is_or:
            or_prompt = prompt
            if allow_workspace:
                or_prompt = (
                    "Note: You are running via API without direct filesystem access to the local workspace; "
                    "rely strictly on the question and any attached context files below, and flag anything "
                    "that requires inspecting workspace files you cannot see.\n\n"
                    + prompt
                )
            out, cost_usd = run_openrouter(
                or_prompt,
                model_slug=slug,
                effort=args.effort,
                web=allow_web,
                no_trace=no_trace,
                timeout=args.timeout,
                api_key=api_key,
            )
        else:
            raise ValueError(f"unknown model: {who}")
        return ModelResult(
            model=who,
            display_name=dname,
            ok=True,
            output=out,
            elapsed_sec=round(time.monotonic() - t0, 1),
            cli_model=cli_model,
            cost_usd=cost_usd,
        )
    except (subprocess.TimeoutExpired, TimeoutError):
        return ModelResult(
            model=who,
            display_name=dname,
            ok=False,
            error=f"Timed out after {args.timeout}s",
            elapsed_sec=round(time.monotonic() - t0, 1),
            cli_model=cli_model,
        )
    except Exception as exc:  # noqa: BLE001
        return ModelResult(
            model=who,
            display_name=dname,
            ok=False,
            error=str(exc),
            elapsed_sec=round(time.monotonic() - t0, 1),
            cli_model=cli_model,
        )


def build_stage1_prompt(
    question: str,
    context_block: str,
    *,
    workspace: bool,
    workspace_dir: Path | None,
    web: bool,
) -> str:
    if workspace and workspace_dir is not None:
        mode_rules = (
            f"Ground rules:\n"
            f"- You are answering independently as one member of a multi-model council.\n"
            f"- You have strictly READ-ONLY access to the workspace at `{workspace_dir}`.\n"
            f"- Inspect relevant files yourself directly; do NOT edit files, run mutating commands, or launch subagents.\n"
            f"- Cite exact file paths (and symbols/lines where helpful) for claims grounded in the workspace.\n"
            f"- {'Web search is permitted if needed.' if web else 'Do NOT use web search.'}\n"
            f"- Write your complete answer directly in clean Markdown. Be direct, concrete, and explicit about tradeoffs or uncertainty."
        )
    else:
        mode_rules = (
            "Ground rules:\n"
            "- You are answering independently as one member of a multi-model council.\n"
            "- Do NOT run shell commands, inspect local files, or launch subagents.\n"
            f"- {'Web search is permitted if needed for current facts.' if web else 'Do NOT use web search; answer from your knowledge and any attached context.'}\n"
            "- Write your complete answer directly in clean Markdown. Be direct, concrete, and explicit about tradeoffs or uncertainty."
        )
    return f"{mode_rules}\n\n## Question\n\n{question.strip()}\n{context_block}"


def build_peer_review_prompt(
    question: str,
    context_block: str,
    peer_responses: list[tuple[str, str]],
) -> str:
    blocks = "\n\n".join(
        f"### {label}\n\n{body}" for label, body in peer_responses
    )
    return f"""\
You are conducting an **anonymized peer review** for a multi-model council.
You are shown answers from other models labeled only by anonymous IDs (your own answer is omitted so you evaluate peers objectively).

Ground rules:
- Do NOT run shell commands, inspect files, or launch subagents.
- Evaluate each peer response strictly on technical accuracy, completeness, clarity, and practical usefulness.
- Be blunt and specific; avoid vague praise.

## Original Question

{question.strip()}
{context_block}

## Anonymized Peer Responses

{blocks}

## Required Output Structure

1. **Errors, unsupported claims, or weak reasoning** (cite the response label, e.g. `Response A`)
2. **Strongest points & insights** (what each peer got right)
3. **Blind spots** (important considerations missed by all shown responses)
4. **Overall ranking** (rank the shown responses best to worst with a 1-2 sentence justification each)
"""


def build_synthesis_prompt(
    question: str,
    context_block: str,
    anon_responses: list[tuple[str, str]],
    peer_reviews: list[tuple[str, str]] | None,
    failed_models: list[ModelResult],
    *,
    workspace: bool,
    workspace_dir: Path | None,
) -> str:
    resp_blocks = "\n\n".join(
        f"### {label}\n\n{body}" for label, body in anon_responses
    )
    review_section = ""
    if peer_reviews:
        rev_blocks = "\n\n".join(
            f"### {reviewer_label}\n\n{body}" for reviewer_label, body in peer_reviews
        )
        review_section = f"\n\n## Anonymized Peer Reviews\n\n{rev_blocks}\n"

    missing_note = ""
    if failed_models:
        failed_list = ", ".join(f"{r.display_name} ({r.error[:120]})" for r in failed_models)
        missing_note = f"\nNote: Some council models failed and are omitted: {failed_list}\n"

    if workspace and workspace_dir is not None:
        tool_rule = (
            f"- You have strictly READ-ONLY access to `{workspace_dir}` if you need to spot-check a disputed claim "
            f"against primary files. Do NOT edit files or launch subagents."
        )
    else:
        tool_rule = "- Do NOT run shell commands, inspect local files, or launch subagents."

    return f"""\
You are the **Chairman / Synthesizer** of a multi-model council.
Below is the user's question and independent answers from multiple models, anonymized and randomly ordered as `Response A`, `Response B`, etc. (plus anonymized peer critiques if included).

Ground rules:
{tool_rule}
- Judge every response strictly on the strength and accuracy of its arguments.
- Reconcile contradictions clearly instead of mushing opposing views into vague hedging.
- When referencing a specific answer, cite its anonymous label (e.g., `Response A`, `Response B`).
- Keep the final synthesis crisp, well-structured, and directly actionable.
{missing_note}
## Original Question

{question.strip()}
{context_block}

## Anonymized Council Responses

{resp_blocks}
{review_section}
## Required Output Structure

1. **Synthesized Answer** — Give the strongest, clearest, unified answer to the question directly.
2. **Where the Models Agree** — High-confidence consensus points.
3. **Key Disagreements & Tradeoffs** — Where responses diverged, which argument is stronger (or what decision criteria separate them), citing `Response A`/`B`/`C`.
4. **Notable Unique Insights** — High-value points, edge cases, or caveats caught by only one response (citing `Response A`/`B`/`C`).
"""


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _anon_label(idx: int) -> str:
    # 0 -> A .. 25 -> Z, 26 -> AA ..
    letters = []
    n = idx
    while True:
        letters.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "Response " + "".join(reversed(letters))


def build_report_markdown(
    *,
    run_id: str,
    timestamp: str,
    question: str,
    mode: str,
    pipeline: str,
    synthesizer: str,
    stage1_results: list[ModelResult],
    peer_results: list[ModelResult],
    synthesis: ModelResult | None,
    label_map: dict[str, str],
) -> str:
    lines: list[str] = [
        f"# Council Report: {run_id}",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Mode:** {mode}",
        f"- **Pipeline:** {pipeline}",
        f"- **Synthesizer:** {display_name_for(synthesizer)}",
    ]
    if label_map:
        legend = " · ".join(f"`{lbl}` = {display_name_for(m)}" for lbl, m in label_map.items())
        lines.append(f"- **Anonymized Key:** {legend}")
    lines += ["", "## Question", "", question.strip(), ""]

    if synthesis is not None:
        lines += ["## Synthesized Answer", ""]
        if synthesis.ok:
            lines += [synthesis.output, ""]
        else:
            lines += [f"> **Synthesis failed ({synthesis.display_name}):** {synthesis.error}", ""]

    lines += [
        "## Council Summary",
        "",
        "| Model | Anonymous Label | Model ID | Status | Time | Cost |",
        "| :--- | :--- | :--- | :--- | ---: | ---: |",
    ]
    for r in stage1_results:
        status = "OK" if r.ok else "ERROR"
        lbl = r.label or "—"
        cost_str = f"${r.cost_usd:.4f}" if r.cost_usd is not None else "—"
        lines.append(
            f"| {_md_cell(r.display_name)} | `{lbl}` | `{_md_cell(r.cli_model)}` | {status} | {r.elapsed_sec:.1f}s | {cost_str} |"
        )
    if synthesis is not None:
        s_status = "OK" if synthesis.ok else "ERROR"
        s_cost = f"${synthesis.cost_usd:.4f}" if synthesis.cost_usd is not None else "—"
        lines.append(
            f"| **Synthesis ({_md_cell(synthesis.display_name)})** | Chairman | `{_md_cell(synthesis.cli_model)}` | {s_status} | {synthesis.elapsed_sec:.1f}s | {s_cost} |"
        )
    lines.append("")

    lines += ["## Individual Model Answers", ""]
    for r in stage1_results:
        lbl_suffix = f" — `{r.label}`" if r.label else ""
        lines += [f"### {r.display_name}{lbl_suffix} ({r.elapsed_sec:.1f}s)", ""]
        if r.ok:
            lines += [r.output, ""]
        else:
            lines += [f"> **Error:** `{r.error}`", ""]

    if peer_results:
        lines += ["## Anonymized Peer Reviews", ""]
        for pr in peer_results:
            lines += [f"### Peer Review by {pr.display_name} ({pr.elapsed_sec:.1f}s)", ""]
            if pr.ok:
                lines += [pr.output, ""]
            else:
                lines += [f"> **Error:** `{pr.error}`", ""]

    return "\n".join(lines).rstrip() + "\n"


def build_report_html(payload: dict[str, object]) -> str:
    data_json = (
        json.dumps(payload, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    title_esc = html_lib.escape(str(payload.get("run_id", "Council Report")))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Council — {title_esc}</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: #ffffff;
    --bg-soft: #f6f8fa;
    --card: #ffffff;
    --border: #d8dee4;
    --text: #1f2328;
    --muted: #656d76;
    --accent: #0969da;
    --accent-soft: rgba(9, 105, 218, 0.1);
    --err: #cf222e;
    --code-bg: #f3f4f6;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0d1117;
      --bg-soft: #161b22;
      --card: #161b22;
      --border: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --accent-soft: rgba(88, 166, 255, 0.14);
      --err: #f85149;
      --code-bg: #21262d;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.6;
  }}
  .wrap {{ max-width: 1200px; margin: 0 auto; padding: 24px 20px 64px; }}
  header {{ border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 18px; }}
  h1 {{ margin: 0 0 8px; font-size: 1.35rem; }}
  .question-box {{
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    margin: 12px 0;
    white-space: pre-wrap;
    font-size: 0.98rem;
  }}
  .meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 16px;
    font-size: 0.85rem;
    color: var(--muted);
  }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
    font-size: 0.78rem;
  }}
  .badge.err {{ background: rgba(207, 34, 46, 0.14); color: var(--err); }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 18px;
    position: sticky;
    top: 0;
    background: var(--bg);
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
    z-index: 10;
  }}
  .tab {{
    border: 1px solid var(--border);
    background: var(--bg-soft);
    color: var(--text);
    padding: 7px 14px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 0.9rem;
    font-weight: 500;
  }}
  .tab.active {{
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 10px;
    margin-bottom: 14px;
  }}
  .grid-3 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 16px;
    align-items: start;
  }}
  .md h1, .md h2, .md h3, .md h4 {{ margin-top: 1.2em; margin-bottom: 0.5em; line-height: 1.3; }}
  .md h1 {{ font-size: 1.35rem; }}
  .md h2 {{ font-size: 1.15rem; border-bottom: 1px solid var(--border); padding-bottom: 4px; }}
  .md h3 {{ font-size: 1.02rem; }}
  .md p {{ margin: 0.6em 0; }}
  .md ul, .md ol {{ padding-left: 1.6em; margin: 0.5em 0; }}
  .md ul ul, .md ol ul, .md ul ol, .md ol ol {{ margin: 0.25em 0 0.35em; }}
  .md li {{ margin: 0.25em 0; }}
  .md li > p {{ margin: 0.35em 0; }}
  .md code {{
    background: var(--code-bg);
    padding: 1px 5px;
    border-radius: 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.88em;
  }}
  .md pre {{
    background: var(--code-bg);
    padding: 12px 14px;
    border-radius: 8px;
    overflow-x: auto;
    border: 1px solid var(--border);
  }}
  .md pre code {{ background: none; padding: 0; }}
  .md blockquote {{
    margin: 0.8em 0;
    padding: 6px 14px;
    border-left: 3px solid var(--accent);
    color: var(--muted);
    background: var(--bg-soft);
    border-radius: 0 6px 6px 0;
  }}
  .md table {{ border-collapse: collapse; width: 100%; margin: 0.9em 0; font-size: 0.92rem; }}
  .md th, .md td {{ border: 1px solid var(--border); padding: 7px 10px; text-align: left; }}
  .md th {{ background: var(--bg-soft); }}
  .err-box {{ color: var(--err); font-family: ui-monospace, Menlo, monospace; white-space: pre-wrap; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1 id="title">Council Report</h1>
    <div class="question-box" id="question"></div>
    <div class="meta" id="meta"></div>
  </header>
  <nav class="tabs" id="tabs"></nav>
  <main id="panels"></main>
</div>
<script>
const DATA = {data_json};

function esc(s) {{
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}}

function renderInline(text) {{
  let s = esc(text);
  const codes = [];
  s = s.replace(/`([^`]+)`/g, (_, c) => {{
    codes.push("<code>" + c + "</code>");
    return "\\u0000CODE" + (codes.length - 1) + "\\u0000";
  }});
  s = s.replace(/\\[([^\\]]+)\\]\\((https?:\\/\\/[^)\\s]+)\\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  s = s.replace(/\\*\\*\\*(.+?)\\*\\*\\*/g, "<strong><em>$1</em></strong>");
  s = s.replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\\*([^*]+)\\*/g, "$1<em>$2</em>");
  s = s.replace(/\\u0000CODE(\\d+)\\u0000/g, (_, idx) => codes[Number(idx)]);
  return s;
}}

function indentWidth(s) {{
  let w = 0;
  for (const ch of s) {{
    if (ch === " ") w += 1;
    else if (ch === "\\t") w += 4;
    else break;
  }}
  return w;
}}

function matchListItem(line) {{
  const m = line.match(/^([ \\t]*)(?:([-*+])|(\\d+)\\.)[ \\t]+(.*)$/);
  if (!m) return null;
  return {{
    indent: indentWidth(m[1]),
    ordered: Boolean(m[3]),
    start: m[3] ? Number(m[3]) : 1,
    content: m[4],
  }};
}}

function parseList(lines, startIdx) {{
  const first = matchListItem(lines[startIdx]);
  const baseIndent = first.indent;
  const ordered = first.ordered;
  const startNum = first.start;
  const items = [];
  let i = startIdx;

  while (i < lines.length) {{
    let k = i;
    while (k < lines.length && /^\\s*$/.test(lines[k])) k++;
    if (k >= lines.length) {{ i = k; break; }}
    const cur = matchListItem(lines[k]);
    if (!cur || cur.indent !== baseIndent || cur.ordered !== ordered) break;
    i = k + 1;

    const blocks = [];
    const leadLines = [cur.content];
    let pendingBlank = false;

    const flushLead = () => {{
      if (leadLines.length) {{
        blocks.push({{ type: "lead", text: leadLines.join(" ") }});
        leadLines.length = 0;
      }}
    }};

    while (i < lines.length) {{
      if (/^\\s*$/.test(lines[i])) {{
        let nextNonBlank = i + 1;
        while (nextNonBlank < lines.length && /^\\s*$/.test(lines[nextNonBlank])) nextNonBlank++;
        if (nextNonBlank >= lines.length) {{ i = nextNonBlank; break; }}
        const nextInd = indentWidth(lines[nextNonBlank]);
        if (nextInd > baseIndent) {{
          pendingBlank = true;
          i = nextNonBlank;
          continue;
        }}
        // Blank line followed by sibling item or dedented block: end this <li>.
        break;
      }}

      const ind = indentWidth(lines[i]);
      if (ind <= baseIndent) break;

      const subItem = matchListItem(lines[i]);
      if (subItem) {{
        flushLead();
        pendingBlank = false;
        const sub = parseList(lines, i);
        blocks.push({{ type: "html", html: sub.html }});
        i = sub.nextIdx;
        continue;
      }}

      if (lines[i].trimStart().startsWith("```")) {{
        flushLead();
        pendingBlank = false;
        const fenceInd = ind;
        const codeLines = [];
        i++;
        while (i < lines.length && !lines[i].trimStart().startsWith("```")) {{
          const stripped = lines[i].replace(new RegExp(`^ {{0,${{fenceInd}}}}`), "");
          codeLines.push(stripped);
          i++;
        }}
        if (i < lines.length) i++;
        blocks.push({{ type: "html", html: "<pre><code>" + esc(codeLines.join("\\n")) + "</code></pre>" }});
        continue;
      }}

      if (pendingBlank || blocks.length > 0) {{
        flushLead();
        pendingBlank = false;
        const paraLines = [];
        while (
          i < lines.length &&
          lines[i].trim() !== "" &&
          indentWidth(lines[i]) > baseIndent &&
          !matchListItem(lines[i]) &&
          !lines[i].trimStart().startsWith("```")
        ) {{
          paraLines.push(lines[i].trim());
          i++;
        }}
        blocks.push({{ type: "html", html: "<p>" + renderInline(paraLines.join(" ")) + "</p>" }});
      }} else {{
        leadLines.push(lines[i].trim());
        i++;
      }}
    }}

    flushLead();
    const hasBlockPara = blocks.some(b => b.type === "html" && b.html.startsWith("<p>"));
    const liHtml = blocks.map(b => {{
      if (b.type === "lead") {{
        return hasBlockPara ? "<p>" + renderInline(b.text) + "</p>" : renderInline(b.text);
      }}
      return b.html;
    }}).join("");
    items.push("<li>" + liHtml + "</li>");
  }}

  const tag = ordered ? "ol" : "ul";
  const openTag = (ordered && startNum !== 1) ? `<ol start="${{startNum}}">` : `<${{tag}}>`;
  return {{ html: `${{openTag}}${{items.join("")}}</${{tag}}>`, nextIdx: i }};
}}

function isTableSep(line) {{
  return /^\\s*\\|?\\s*:?-+:?\\s*(\\|\\s*:?-+:?\\s*)+\\|?\\s*$/.test(line);
}}

function isHr(line) {{
  return /^\\s*(?:---+|\\*\\*\\*+|___+)\\s*$/.test(line);
}}

function renderMarkdown(md) {{
  const lines = String(md || "").replace(/\\r\\n/g, "\\n").split("\\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {{
    const line = lines[i];
    if (line.trimStart().startsWith("```")) {{
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trimStart().startsWith("```")) {{
        codeLines.push(lines[i]);
        i++;
      }}
      if (i < lines.length) i++;
      out.push("<pre><code>" + esc(codeLines.join("\\n")) + "</code></pre>");
      continue;
    }}
    if (/^\\s*$/.test(line)) {{ i++; continue; }}
    const h = line.match(/^(#{{1,6}})\\s+(.*)$/);
    if (h) {{
      const lvl = h[1].length;
      out.push(`<h${{lvl}}>${{renderInline(h[2])}}</h${{lvl}}>`);
      i++;
      continue;
    }}
    if (isHr(line)) {{ out.push("<hr/>"); i++; continue; }}
    if (line.startsWith(">")) {{
      const q = [];
      while (i < lines.length && lines[i].startsWith(">")) {{
        q.push(lines[i].replace(/^>\\s?/, ""));
        i++;
      }}
      out.push("<blockquote>" + q.map(renderInline).join("<br/>") + "</blockquote>");
      continue;
    }}
    if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {{
      const splitRow = (r) => r.trim().replace(/^\\|/, "").replace(/\\|$/, "").split("|").map(c => c.trim());
      const headers = splitRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {{
        rows.push(splitRow(lines[i]));
        i++;
      }}
      let tbl = "<table><thead><tr>" + headers.map(c => "<th>" + renderInline(c) + "</th>").join("") + "</tr></thead><tbody>";
      for (const r of rows) {{
        tbl += "<tr>" + r.map(c => "<td>" + renderInline(c) + "</td>").join("") + "</tr>";
      }}
      tbl += "</tbody></table>";
      out.push(tbl);
      continue;
    }}
    if (matchListItem(line)) {{
      const parsedList = parseList(lines, i);
      out.push(parsedList.html);
      i = parsedList.nextIdx;
      continue;
    }}
    const para = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].trimStart().startsWith("```") &&
      !/^#{{1,6}}\\s+/.test(lines[i]) &&
      !isHr(lines[i]) &&
      !lines[i].startsWith(">") &&
      !matchListItem(lines[i]) &&
      !(lines[i].includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1]))
    ) {{
      para.push(lines[i]);
      i++;
    }}
    out.push("<p>" + renderInline(para.join(" ")) + "</p>");
  }}
  return out.join("\\n");
}}

function makeCard(title, badgeText, isErr, bodyMd, extraErr) {{
  const body = isErr
    ? `<div class="err-box">${{esc(extraErr || "Error")}}</div>`
    : `<div class="md">${{renderMarkdown(bodyMd)}}</div>`;
  return `
    <div class="card">
      <div class="card-head">
        <strong>${{esc(title)}}</strong>
        <span class="badge ${{isErr ? "err" : ""}}">${{esc(badgeText)}}</span>
      </div>
      ${{body}}
    </div>`;
}}

document.getElementById("title").textContent = "Council — " + DATA.run_id;
document.getElementById("question").textContent = DATA.question;

const metaParts = [
  `<span><strong>Time:</strong> ${{esc(DATA.timestamp)}}</span>`,
  `<span><strong>Mode:</strong> ${{esc(DATA.mode)}}</span>`,
  `<span><strong>Pipeline:</strong> ${{esc(DATA.pipeline)}}</span>`,
];
if (DATA.label_map && Object.keys(DATA.label_map).length) {{
  const legend = Object.entries(DATA.label_map)
    .map(([k, v]) => `${{k}} = ${{DATA.display_names[v] || v}}`)
    .join(" · ");
  metaParts.push(`<span><strong>Key:</strong> ${{esc(legend)}}</span>`);
}}
document.getElementById("meta").innerHTML = metaParts.join("");

const tabDefs = [];
if (DATA.synthesis) {{
  tabDefs.push({{
    id: "synthesis",
    label: "Synthesis",
    html: makeCard(
      "Synthesized Answer (" + DATA.synthesis.display_name + ")",
      DATA.synthesis.ok ? DATA.synthesis.elapsed_sec + "s" : "ERROR",
      !DATA.synthesis.ok,
      DATA.synthesis.output,
      DATA.synthesis.error
    ),
  }});
}}

tabDefs.push({{
  id: "side-by-side",
  label: "Side-by-Side (" + DATA.stage1.length + ")",
  html: '<div class="grid-3">' + DATA.stage1.map(r =>
    makeCard(
      r.display_name + (r.label ? " — " + r.label : ""),
      r.ok ? r.elapsed_sec + "s" : "ERROR",
      !r.ok,
      r.output,
      r.error
    )
  ).join("") + "</div>",
}});

DATA.stage1.forEach((r, idx) => {{
  tabDefs.push({{
    id: "model-" + idx,
    label: r.display_name + (r.label ? " (" + r.label.replace("Response ", "") + ")" : ""),
    html: makeCard(
      r.display_name + (r.label ? " — " + r.label : ""),
      r.ok ? r.elapsed_sec + "s" : "ERROR",
      !r.ok,
      r.output,
      r.error
    ),
  }});
}});

if (DATA.peer_reviews && DATA.peer_reviews.length) {{
  tabDefs.push({{
    id: "peer-reviews",
    label: "Peer Reviews (" + DATA.peer_reviews.length + ")",
    html: '<div class="grid-3">' + DATA.peer_reviews.map(r =>
      makeCard("Review by " + r.display_name, r.ok ? r.elapsed_sec + "s" : "ERROR", !r.ok, r.output, r.error)
    ).join("") + "</div>",
  }});
}}

const tabsEl = document.getElementById("tabs");
const panelsEl = document.getElementById("panels");

tabDefs.forEach((t, idx) => {{
  const btn = document.createElement("button");
  btn.className = "tab" + (idx === 0 ? " active" : "");
  btn.textContent = t.label;
  btn.onclick = () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("panel-" + t.id).classList.add("active");
  }};
  tabsEl.appendChild(btn);

  const panel = document.createElement("section");
  panel.id = "panel-" + t.id;
  panel.className = "panel" + (idx === 0 ? " active" : "");
  panel.innerHTML = t.html;
  panelsEl.appendChild(panel);
}});
</script>
</body>
</html>
"""


def open_in_browser(path: Path) -> None:
    if platform.system() == "Darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        opener = shutil.which("xdg-open")
        if opener:
            subprocess.run([opener, str(path)], check=False)


def cmd_check() -> None:
    cfg = load_config()
    aliases = get_or_aliases(cfg)
    missing = False
    for name in LOCAL_MODELS:
        p = find_bin(name)
        status = p if p else "NOT FOUND"
        if not p:
            missing = True
        print(f"{name:10s} ({display_name_for(name)}): {status}")
    or_key = get_openrouter_key(cfg)
    if or_key:
        src = "OPENROUTER_API_KEY env" if os.environ.get("OPENROUTER_API_KEY", "").strip() else str(DEFAULT_CONFIG_PATH)
        print(f"{'openrouter':10s} (OpenRouter API): CONFIGURED ({src})")
    else:
        print(f"{'openrouter':10s} (OpenRouter API): NOT SET (export OPENROUTER_API_KEY or set in {DEFAULT_CONFIG_PATH})")
    defaults = resolve_default_models(cfg)
    default_syn = resolve_default_synthesizer(cfg)
    print(f"\nDefault models:      {', '.join(defaults)}")
    print(f"Default synthesizer: {default_syn} ({display_name_for(default_syn)})")
    print("OpenRouter aliases:")
    for alias, slug in aliases.items():
        print(f"  {alias:10s} -> {slug}")
    if missing:
        sys.exit(1)


def cmd_or_models(query: str) -> None:
    req = urllib.request.Request(
        OPENROUTER_MODELS_URL,
        headers={"User-Agent": "council-cli/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"error: failed to fetch OpenRouter models: {exc}")
    items = payload.get("data", []) if isinstance(payload, dict) else []
    needle = query.strip().lower()
    matches = []
    for item in items:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id", ""))
        name = str(item.get("name", ""))
        if needle and needle not in mid.lower() and needle not in name.lower():
            continue
        ctx = item.get("context_length") or 0
        pricing = item.get("pricing") or {}
        try:
            p_in = float(pricing.get("prompt", 0)) * 1_000_000
            p_out = float(pricing.get("completion", 0)) * 1_000_000
            price_str = f"${p_in:.2f}/${p_out:.2f} per 1M"
        except Exception:  # noqa: BLE001
            price_str = "n/a"
        matches.append((mid, ctx, price_str, name))
    matches.sort(key=lambda x: x[0])
    if not matches:
        print(f"No OpenRouter models matched {query!r}.")
        return
    for mid, ctx, price_str, name in matches[:40]:
        ctx_str = f"{ctx // 1000}k" if ctx else "?"
        print(f"{mid:44s}  ctx={ctx_str:6s}  {price_str:20s}  {name}")
    if len(matches) > 40:
        print(f"... ({len(matches) - 40} more matches; pass a narrower filter)")


def cmd_canary(
    models: list[str],
    args: argparse.Namespace,
    *,
    aliases: dict[str, str] | None = None,
    api_key: str | None = None,
) -> None:
    prompt = (
        "Without using any tools, answer in 2 short lines:\n"
        "1. Do you have any CLAUDE.md, GEMINI.md, AGENTS.md, or prior user memory loaded? List names or say NONE.\n"
        "2. Reply OK if you received this prompt."
    )
    with tempfile.TemporaryDirectory(prefix="council-canary-") as tmp_str:
        tmp = Path(tmp_str)
        eprint(f"Running isolation canary ({', '.join(models)})...")
        results_map: dict[str, ModelResult] = {}
        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            fut_to_model = {
                pool.submit(
                    invoke_cli, m, prompt, tmp, args,
                    allow_workspace=False, allow_web=False, aliases=aliases, api_key=api_key,
                ): m
                for m in models
            }
            for fut in as_completed(fut_to_model):
                m = fut_to_model[fut]
                results_map[m] = fut.result()
        failed = False
        for m in models:
            res = results_map[m]
            print(f"=== {res.display_name} ({res.elapsed_sec:.1f}s) ===")
            if res.ok:
                print(res.output)
            else:
                failed = True
                print(f"ERROR: {res.error}")
        if failed:
            sys.exit(1)


def cmd_list(runs_dir: Path) -> None:
    if not runs_dir.exists():
        print("No saved council runs yet.")
        return
    dirs = sorted((p for p in runs_dir.iterdir() if p.is_dir()), reverse=True)
    if not dirs:
        print("No saved council runs yet.")
        return
    for d in dirs[:25]:
        meta_path = d / "run.json"
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                q = str(data.get("question", "")).replace("\n", " ").strip()
                if len(q) > 72:
                    q = q[:69] + "..."
                pipe = data.get("pipeline", "")
                print(f"{d.name}  [{pipe}]  {q}")
                continue
            except Exception:  # noqa: BLE001
                pass
        print(d.name)


def cmd_show(runs_dir: Path, run_id: str, do_open: bool) -> None:
    if not runs_dir.exists():
        sys.exit("error: no saved council runs yet")
    if run_id == "latest":
        dirs = sorted((p for p in runs_dir.iterdir() if p.is_dir()), reverse=True)
        if not dirs:
            sys.exit("error: no saved council runs yet")
        target = dirs[0]
    else:
        runs_root = runs_dir.resolve()
        target = (runs_root / run_id).resolve()
        if runs_root not in target.parents or not target.is_dir():
            sys.exit(f"error: run not found: {run_id}")
    if do_open:
        html_path = target / "report.html"
        if not html_path.exists():
            sys.exit(f"error: missing {html_path}")
        open_in_browser(html_path)
        print(f"Opened {html_path}")
    else:
        md_path = target / "report.md"
        if not md_path.exists():
            sys.exit(f"error: missing {md_path}")
        print(md_path.read_text(encoding="utf-8"))


def resolve_default_models(cfg: dict[str, object] | None = None) -> list[str]:
    cfg = load_config() if cfg is None else cfg
    cfg_defaults = cfg.get("default_models")
    if isinstance(cfg_defaults, list) and cfg_defaults:
        return [str(m).strip() for m in cfg_defaults if str(m).strip()]
    if get_openrouter_key(cfg):
        return list(PRESETS["5"])
    return list(PRESETS["3"])


def resolve_default_synthesizer(cfg: dict[str, object] | None = None) -> str:
    cfg = load_config() if cfg is None else cfg
    val = str(cfg.get("default_synthesizer", "") or "").strip()
    return val or "claude"


def parse_models(raw: str, aliases: dict[str, str] | None = None) -> list[str]:
    aliases = get_or_aliases() if aliases is None else aliases
    models: list[str] = []
    for item in raw.split(","):
        m = item.strip()
        if not m:
            continue
        low = m.lower()
        key = low if (low in LOCAL_MODELS or low in aliases) else m
        if key not in LOCAL_MODELS and not is_openrouter_model(key, aliases):
            valid = ", ".join(list(LOCAL_MODELS) + sorted(aliases.keys()) + ["or:<provider/model>"])
            sys.exit(f"error: unknown model {m!r} (choose from {valid})")
        if key not in models:
            models.append(key)
    if not models:
        sys.exit("error: --models cannot be empty")
    return models


def resolve_question(args: argparse.Namespace) -> str:
    if args.file:
        p = Path(args.file).expanduser()
        if not p.exists():
            sys.exit(f"error: question file not found: {args.file}")
        return p.read_text(encoding="utf-8").strip()
    if args.question:
        if args.question == ["-"]:
            text = sys.stdin.read().strip()
            if not text:
                sys.exit("error: empty stdin")
            return text
        return " ".join(args.question).strip()
    if not sys.stdin.isatty():
        text = sys.stdin.read().strip()
        if text:
            return text
    sys.exit("error: provide a question, --file <path>, or pipe text via stdin (see `council --help`)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="council",
        description="Ask agy (Gemini), claude (Claude), and codex (OpenAI) a question in parallel and synthesize their answers.",
    )
    ap.add_argument("question", nargs="*", help="Question to ask (or `-` to read from stdin)")
    ap.add_argument("-f", "--file", default=None, help="Read the question from a file")
    ap.add_argument(
        "-p", "--peer-review", action="store_true",
        help="Enable 3-stage LLM Council mode (adds anonymized peer review before synthesis)",
    )
    ap.add_argument(
        "-w", "--workspace", action="store_true",
        help="Allow models read-only access to the current working directory (general Q&A by default)",
    )
    ap.add_argument(
        "--dir", default=None,
        help="Explicit workspace directory for read-only access (implies --workspace)",
    )
    ap.add_argument(
        "-c", "--context", action="append", default=[],
        help="Attach a file inline into the prompt (repeatable; works in general Q&A mode)",
    )
    ap.add_argument("--web", action="store_true", help="Allow live web search (disabled by default; uses `:online` on OpenRouter)")
    ap.add_argument(
        "--preset", choices=tuple(PRESETS.keys()), default=None,
        help="Named model preset: 3 (agy,claude,codex), 5 (+deepseek,kimi), fast (agy,claude,deepseek,kimi,mistral), asia (+deepseek,qwen), jp-zdr (+qwen-zdr,kimi)",
    )
    ap.add_argument(
        "--models", default=None,
        help="Comma-separated models (local: agy,claude,codex; OpenRouter aliases: deepseek,grok,kimi,qwen,qwen-zdr,glm,mistral; or any or:<provider/model>)",
    )
    ap.add_argument(
        "--synthesizer", default=None,
        help="Which model synthesizes the final answer (default: claude, or default_synthesizer in config.json; accepts claude, codex, agy, any OpenRouter alias/slug, or `none`)",
    )
    ap.add_argument("--no-synthesize", action="store_true", help="Alias for --synthesizer none")
    ap.add_argument("--agy-model", default=None, help="Optional `agy --model` override")
    ap.add_argument("--claude-model", default=None, help="Optional `claude --model` override (e.g. opus, sonnet)")
    ap.add_argument("--codex-model", default=None, help="Optional `codex --model` override (e.g. gpt-5.4)")
    ap.add_argument("--deepseek-model", default=None, help="Optional OpenRouter slug override for `deepseek`")
    ap.add_argument("--grok-model", default=None, help="Optional OpenRouter slug override for `grok`")
    ap.add_argument("--kimi-model", default=None, help="Optional OpenRouter slug override for `kimi`")
    ap.add_argument("--qwen-model", default=None, help="Optional OpenRouter slug override for `qwen`")
    ap.add_argument("--qwen-zdr-model", default=None, help="Optional OpenRouter slug override for `qwen-zdr`")
    ap.add_argument("--glm-model", default=None, help="Optional OpenRouter slug override for `glm`")
    ap.add_argument("--mistral-model", default=None, help="Optional OpenRouter slug override for `mistral`")
    ap.add_argument(
        "--effort", default=None, choices=("low", "medium", "high", "xhigh", "max"),
        help="Optional reasoning effort (`max` maps to `xhigh` for codex & OpenRouter)",
    )
    ap.add_argument("--timeout", type=int, default=300, help="Per-model timeout in seconds (default: 300)")
    ap.add_argument("--out", default=None, help="Custom output directory for this run")
    ap.add_argument("--no-save", action="store_true", help="Do not save run files to disk")
    ap.add_argument(
        "--no-trace", action="store_true",
        help="Minimize local & provider trace: implies --no-save, disables Claude/Codex telemetry, deletes the temporary agy conversation, and enforces OpenRouter ZDR + data_collection=deny (fails closed if unavailable)",
    )
    ap.add_argument("--open", action="store_true", help="Open the generated report.html in your browser")
    ap.add_argument(
        "--format", choices=("markdown", "summary", "json"), default="markdown",
        help="Stdout format: markdown (default: full report), summary (synthesis + paths), or json",
    )
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any model fails")
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed for anonymized label shuffle")

    # Utility operations
    ap.add_argument("--list", action="store_true", help="List recent saved council runs")
    ap.add_argument("--show", nargs="?", const="latest", default=None, help="Show a past run (default: latest; combine with --open)")
    ap.add_argument("--check", action="store_true", help="Check local CLIs, OpenRouter key status, and alias mappings")
    ap.add_argument("--canary", action="store_true", help="Verify memory isolation across the selected models")
    ap.add_argument("--or-models", nargs="?", const="", default=None, help="Search live OpenRouter model IDs (optional substring filter, e.g. --or-models deepseek)")
    ap.add_argument("--ui", action="store_true", help="Launch the local web UI (127.0.0.1) to run and configure the council")
    ap.add_argument("--port", type=int, default=8765, help="Port for --ui server (default: 8765)")
    ap.add_argument("--no-browser", action="store_true", help="With --ui, do not auto-open the browser")
    ap.add_argument("--stdin-json", action="store_true", help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    cfg = load_config()
    aliases = get_or_aliases(cfg)

    if args.ui:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import council_ui
        council_ui.serve_ui(port=args.port, open_browser=not args.no_browser)
        return
    if args.check:
        cmd_check()
        return
    if args.or_models is not None:
        cmd_or_models(args.or_models)
        return
    if args.list:
        cmd_list(DEFAULT_RUNS_DIR)
        return
    if args.show is not None:
        cmd_show(DEFAULT_RUNS_DIR, args.show, args.open)
        return

    if args.timeout < 5:
        sys.exit("error: --timeout must be at least 5 seconds")
    api_key = get_openrouter_key(cfg)

    if args.models:
        models = parse_models(args.models, aliases)
    elif args.preset:
        models = list(PRESETS[args.preset])
    else:
        models = resolve_default_models(cfg)

    if args.canary:
        cmd_canary(models, args, aliases=aliases, api_key=api_key)
        return

    inline_files: list[tuple[str, str]] = []
    if args.stdin_json:
        try:
            stdin_obj = json.loads(sys.stdin.read())
        except json.JSONDecodeError as exc:
            sys.exit(f"error: invalid --stdin-json payload: {exc}")
        if not isinstance(stdin_obj, dict):
            sys.exit("error: --stdin-json payload must be a JSON object")
        question = str(stdin_obj.get("question", "") or "").strip()
        if not question:
            sys.exit("error: empty question in --stdin-json payload")
        raw_uploads = stdin_obj.get("uploaded_files") or []
        if isinstance(raw_uploads, list):
            for idx, uf in enumerate(raw_uploads):
                if isinstance(uf, dict):
                    name = Path(str(uf.get("name", f"context-{idx + 1}.txt"))).name or f"context-{idx + 1}.txt"
                    inline_files.append((name, str(uf.get("content", ""))))
    else:
        question = resolve_question(args)
    context_block = read_context_files(args.context, inline_files=inline_files)
    synthesizer_raw = "none" if args.no_synthesize else (args.synthesizer or resolve_default_synthesizer(cfg)).strip()
    if synthesizer_raw.lower() == "none":
        synthesizer = "none"
    else:
        low_syn = synthesizer_raw.lower()
        synthesizer = low_syn if (low_syn in LOCAL_MODELS or low_syn in aliases) else synthesizer_raw
        if synthesizer not in LOCAL_MODELS and not is_openrouter_model(synthesizer, aliases):
            sys.exit(f"error: unknown --synthesizer {synthesizer_raw!r}")

    workspace_enabled = bool(args.workspace or args.dir)
    workspace_dir: Path | None = None
    if workspace_enabled:
        workspace_dir = Path(args.dir).expanduser().resolve() if args.dir else Path.cwd().resolve()
        if not workspace_dir.is_dir():
            sys.exit(f"error: workspace directory does not exist: {workspace_dir}")
        or_in_run = [m for m in models if is_openrouter_model(m, aliases)]
        if or_in_run:
            eprint(
                f"note: OpenRouter model(s) ({', '.join(or_in_run)}) cannot browse workspace files directly; "
                "pass key files via --context or use --preset 3 for full local file inspection."
            )

    now = dt.datetime.now()
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    run_id = f"{now.strftime('%Y-%m-%d_%H%M%S')}-{slugify(question)}"
    mode_label = f"workspace read-only ({workspace_dir})" if workspace_enabled else "general Q&A"
    if args.web:
        mode_label += " + web"
    if args.no_trace:
        mode_label += " + no-trace"
    pipeline_label = "3-stage LLM Council (peer review)" if args.peer_review else "2-stage MoA"
    if synthesizer == "none":
        pipeline_label += " (raw only)"

    stage1_prompt = build_stage1_prompt(
        question,
        context_block,
        workspace=workspace_enabled,
        workspace_dir=workspace_dir,
        web=args.web,
    )

    with tempfile.TemporaryDirectory(prefix="council-isolated-") as iso_tmp_str:
        iso_tmp = Path(iso_tmp_str)
        run_cwd = workspace_dir if (workspace_enabled and workspace_dir is not None) else iso_tmp

        eprint(f"[Stage 1] Asking {', '.join(models)} in parallel ({mode_label})...")
        stage1_map: dict[str, ModelResult] = {}
        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            fut_to_model = {
                pool.submit(
                    invoke_cli,
                    m,
                    stage1_prompt,
                    run_cwd,
                    args,
                    allow_workspace=workspace_enabled,
                    allow_web=args.web,
                    aliases=aliases,
                    api_key=api_key,
                ): m
                for m in models
            }
            for fut in as_completed(fut_to_model):
                m = fut_to_model[fut]
                res = fut.result()
                stage1_map[m] = res
                state = "OK" if res.ok else f"ERROR: {res.error[:100]}"
                cost_note = f", ${res.cost_usd:.4f}" if res.cost_usd is not None else ""
                eprint(f"  - {res.display_name}: {state} ({res.elapsed_sec:.1f}s{cost_note})")

        stage1_results = [stage1_map[m] for m in models]
        ok_results = [r for r in stage1_results if r.ok]
        failed_results = [r for r in stage1_results if not r.ok]

        if args.strict and failed_results:
            sys.exit(f"error: {len(failed_results)} model(s) failed under --strict mode")
        if not ok_results:
            sys.exit("error: all models failed")

        # Randomly shuffle successful responses into Response A, B, C...
        rng = random.Random(args.seed)
        shuffled_ok = list(ok_results)
        rng.shuffle(shuffled_ok)
        label_map: dict[str, str] = {}
        anon_responses: list[tuple[str, str]] = []
        for idx, res in enumerate(shuffled_ok):
            lbl = _anon_label(idx)
            res.label = lbl
            label_map[lbl] = res.model
            anon_responses.append((lbl, res.output))

        # Optional Stage 2: Anonymized peer review
        peer_results: list[ModelResult] = []
        anon_peer_reviews: list[tuple[str, str]] = []
        if args.peer_review and len(ok_results) >= 2:
            eprint(f"[Stage 2] Running anonymized peer review across {len(ok_results)} models...")
            review_prompts: dict[str, str] = {}
            for r in ok_results:
                peers = [(other.label, other.output) for other in shuffled_ok if other.model != r.model]
                review_prompts[r.model] = build_peer_review_prompt(question, context_block, peers)

            peer_map: dict[str, ModelResult] = {}
            with ThreadPoolExecutor(max_workers=len(ok_results)) as pool:
                fut_to_model = {
                    pool.submit(
                        invoke_cli,
                        r.model,
                        review_prompts[r.model],
                        iso_tmp,
                        args,
                        allow_workspace=False,
                        allow_web=False,
                        aliases=aliases,
                        api_key=api_key,
                    ): r.model
                    for r in ok_results
                }
                for fut in as_completed(fut_to_model):
                    m = fut_to_model[fut]
                    pr = fut.result()
                    peer_map[m] = pr
                    state = "OK" if pr.ok else f"ERROR: {pr.error[:100]}"
                    cost_note = f", ${pr.cost_usd:.4f}" if pr.cost_usd is not None else ""
                    eprint(f"  - Peer review by {pr.display_name}: {state} ({pr.elapsed_sec:.1f}s{cost_note})")
            for r in ok_results:
                pr = peer_map[r.model]
                peer_results.append(pr)
                if pr.ok:
                    anon_peer_reviews.append((f"Peer review by author of {r.label}", pr.output))

        # Synthesis stage
        synthesis_res: ModelResult | None = None
        if synthesizer != "none":
            stage_num = 3 if args.peer_review else 2
            eprint(f"[Stage {stage_num}] Synthesizing with {display_name_for(synthesizer)}...")
            syn_prompt = build_synthesis_prompt(
                question,
                context_block,
                anon_responses,
                anon_peer_reviews if anon_peer_reviews else None,
                failed_results,
                workspace=workspace_enabled,
                workspace_dir=workspace_dir,
            )
            synthesis_res = invoke_cli(
                synthesizer,
                syn_prompt,
                run_cwd,
                args,
                allow_workspace=workspace_enabled,
                allow_web=False,
                aliases=aliases,
                api_key=api_key,
            )
            state = "OK" if synthesis_res.ok else f"ERROR: {synthesis_res.error[:100]}"
            s_cost = f", ${synthesis_res.cost_usd:.4f}" if synthesis_res.cost_usd is not None else ""
            eprint(f"  - Synthesis ({synthesis_res.display_name}): {state} ({synthesis_res.elapsed_sec:.1f}s{s_cost})")

    report_md = build_report_markdown(
        run_id=run_id,
        timestamp=timestamp,
        question=question,
        mode=mode_label,
        pipeline=pipeline_label,
        synthesizer=synthesizer,
        stage1_results=stage1_results,
        peer_results=peer_results,
        synthesis=synthesis_res,
        label_map=label_map,
    )

    display_map = {m: display_name_for(m) for m in models}
    if synthesizer != "none":
        display_map[synthesizer] = display_name_for(synthesizer)

    payload: dict[str, object] = {
        "run_id": run_id,
        "timestamp": timestamp,
        "question": question,
        "mode": mode_label,
        "pipeline": pipeline_label,
        "synthesizer": synthesizer,
        "display_names": display_map,
        "label_map": label_map,
        "stage1": [asdict(r) for r in stage1_results],
        "peer_reviews": [asdict(r) for r in peer_results],
        "synthesis": asdict(synthesis_res) if synthesis_res is not None else None,
        "files": {},
    }

    out_dir: Path | None = None
    if not (args.no_save or args.no_trace):
        out_dir = Path(args.out).expanduser().resolve() if args.out else (DEFAULT_RUNS_DIR / run_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "question.md").write_text(question + "\n", encoding="utf-8")
        files_map: dict[str, str] = {"dir": str(out_dir), "question": str(out_dir / "question.md")}
        for r in stage1_results:
            p = out_dir / f"{model_file_stem(r.model)}.md"
            body = r.output if r.ok else f"ERROR: {r.error}"
            p.write_text(f"# {r.display_name} ({r.label or 'failed'})\n\n{body}\n", encoding="utf-8")
            files_map[r.model] = str(p)
        for pr in peer_results:
            p = out_dir / f"peer-review-{model_file_stem(pr.model)}.md"
            body = pr.output if pr.ok else f"ERROR: {pr.error}"
            p.write_text(f"# Peer Review — {pr.display_name}\n\n{body}\n", encoding="utf-8")
            files_map[f"peer_review_{pr.model}"] = str(p)
        if synthesis_res is not None:
            p = out_dir / "synthesis.md"
            body = synthesis_res.output if synthesis_res.ok else f"ERROR: {synthesis_res.error}"
            p.write_text(f"# Synthesis ({synthesis_res.display_name})\n\n{body}\n", encoding="utf-8")
            files_map["synthesis"] = str(p)
        report_md_path = out_dir / "report.md"
        report_md_path.write_text(report_md, encoding="utf-8")
        files_map["report_md"] = str(report_md_path)
        payload["files"] = files_map
        report_html_path = out_dir / "report.html"
        report_html_path.write_text(build_report_html(payload), encoding="utf-8")
        files_map["report_html"] = str(report_html_path)
        (out_dir / "run.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        files_map["run_json"] = str(out_dir / "run.json")
        eprint(f"\nSaved run to {out_dir}")
        eprint(f"  Markdown: {report_md_path}")
        eprint(f"  HTML UI:  {report_html_path}")
        if args.open:
            open_in_browser(report_html_path)
    elif args.open:
        eprint("note: --open ignored under --no-trace/--no-save (nothing written to disk; use --ui for in-memory HTML view)")

    if args.format == "json":
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif args.format == "summary":
        if synthesis_res is not None and synthesis_res.ok:
            if label_map:
                legend = " · ".join(f"`{lbl}` = {display_name_for(m)}" for lbl, m in label_map.items())
                print(f"_Anonymized Key: {legend}_\n")
            print(synthesis_res.output)
        else:
            print(report_md)
        if out_dir is not None:
            print(f"\n---\nFull report: {out_dir / 'report.md'}\nTabbed HTML: {out_dir / 'report.html'}")
    else:
        print(report_md)

    if len(ok_results) < 2 and len(models) >= 2:
        sys.exit(2)


if __name__ == "__main__":
    main()
