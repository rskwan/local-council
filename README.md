# local-council

A zero-dependency Python CLI, local web UI, and agent skill bundle for running a **multi-model LLM council** from your terminal or coding agent.

Send one question in parallel to your locally authenticated coding CLIs (`agy`, `claude`, `codex`) — plus optional OpenRouter models (`deepseek`, `grok`, `kimi`, `qwen`, `qwen-zdr`, `glm`, `mistral`, or any `or:<provider/model>`) — inspect every individual answer side by side, and have an anonymized Chairman synthesize consensus, disagreements, and unique insights.

## Why This Exists

Single-model answers are prone to blind spots, sycophancy, and idiosyncratic framing. Multi-model patterns like **Mixture-of-Agents (MoA)**, Andrej Karpathy's **LLM Council**, and structured cross-vendor review may reduce these failure modes — though whether extra models beat resampling one strong model depends on the task and verification workflow (see [`eval/PROTOCOL.md`](eval/PROTOCOL.md)).

`local-council` was built to:

1. **Reuse local CLI subscriptions first (no separate API charge):** Fan out across `agy` (Gemini), `claude` (Claude Code), and `codex` (OpenAI Codex) out of the box, with Chairman synthesis also running locally (subject to your existing CLI subscription quotas and limits).
2. **Scale up with OpenRouter when needed:** Drop in an `OPENROUTER_API_KEY` to mix external models into the same run while keeping local CLIs and synthesis on your existing subscriptions.
3. **Reduce cross-contamination and label bias:** Every model runs blind in an isolated temporary directory with memory/config loading disabled (`--canary` checks for common leakage paths), and responses are randomly shuffled and anonymized (`Response A`, `Response B`, …) before peer review and synthesis to reduce vendor-label bias (models can still share priors or recognize writing style, and consensus is not proof).
4. **Stay zero-dependency and privacy-conscious:** Pure Python 3.10+ standard library (CLI, HTML report generator, and `127.0.0.1` web UI), with separate controls for local persistence (`--no-save` / `--save-local`), provider retention (`--no-trace`), and context access (`--workspace` / `-c`), plus an advisory PII pre-flight scanner (`check_private.py`).
5. **Integrate directly into coding agents:** Ships a shared `/council` skill for both **Antigravity** and **Claude Code**.

## Pipeline

### Default: 2-Stage Mixture-of-Agents (MoA)
1. **Stage 1 (Parallel, Blind):** Every selected model answers the question independently.
2. **Stage 2 (Chairman Synthesis):** Successful responses are randomly shuffled and anonymized as `Response A`, `Response B`, …; the Chairman (default: `claude`) synthesizes a unified answer covering consensus, key disagreements, and unique insights.

### Optional: 3-Stage LLM Council (`--peer-review`)
Adds an anonymized peer-review round between Stage 1 and synthesis where each model critiques and ranks the other models' responses (excluding its own) before the Chairman writes the final synthesis.

### Optional: Challenge Mode (`--mode challenge`)
For plans, design docs, writing drafts, or diffs: each model independently raises at most 3 concrete, evidence-quoted objections (returning 0 is valid) plus optional context requests. There is **no Chairman by default** — Python validates the output, checks verbatim quotes against the input packet, flags partial/invalid responses explicitly, and builds a deterministic **Challenge Ledger** (`O1`, `O2`, …) with verdict write-back (`--resolve` or clickable pills in the local web UI).

## Features

- **Single Source of Truth (`scripts/models.json`):** Local CLIs, OpenRouter aliases, display names, presets, effort mappings, and UI comparison metadata all live in [`scripts/models.json`](scripts/models.json) and are shared across the CLI, web UI, and agent skills. Run `council --check` to see the live list of models, presets, and aliases.
- **Named Presets (shared between CLI `--preset` and Web UI):**
  - `3` — local CLIs only (no separate API charge, works with `--workspace`)
  - `5` — default 5-model mix (3 local CLIs + 2 OpenRouter models, ZDR-compatible)
  - `pack` — cheap large-doc audits & budget ZDR Japanese
  - `jp` — Japanese nuance, keigo & formal writing (non-ZDR)
  - `jp-zdr` — ZDR-compatible flagship Japanese preset
  - `fast` — skips Codex for faster runs
- **General Q&A or Read-Only Workspace Inspection:** General Q&A by default (isolated temp `cwd`); pass `--workspace` / `--dir <path>` for read-only repo inspection, or `-c <file>` to attach specific context files inline (works with both local CLIs and OpenRouter).
- **Local Web UI (`council --ui`):** Stdlib `ThreadingHTTPServer` bound strictly to `127.0.0.1:8765` with CSRF protection, preset pills, model checklist, file upload, live progress logs, in-memory viewing for `--no-trace` runs, and recent run history.
- **Self-Contained Tabbed HTML & Markdown Reports:** Saved to `~/.local/share/council/runs/<run-id>/` (`report.html`, `report.md`, `run.json`, and per-model `.md` files).
- **Privacy & Isolation Tools:**
  - `--no-trace` — skips writing to disk (unless combined with `--save-local`), disables Claude/Codex telemetry, deletes the temporary `agy` conversation, and enforces OpenRouter `data_collection: "deny"` + `zdr: true` + `allow_fallbacks: false` (failing closed if no ZDR endpoint exists). Local CLI server-side retention still follows each provider's account privacy settings.
  - `--canary` — regression check verifying that selected models do not report loaded `CLAUDE.md`, `GEMINI.md`, `AGENTS.md`, or prior user memory.
  - `scripts/check_private.py` — advisory pre-flight scan for emails, links, phone numbers, handles, issue numbers, dollar amounts, and custom terms in `~/.config/council/private-terms.txt` (cannot catch identifying prose descriptions; review sensitive text yourself).
  - `scripts/save_run.py` — imports a `--no-trace --format json` output into local run history (or pass `--no-trace --save-local` directly to save locally without changing provider-side settings).

## Prerequisites

- **Python 3.10+** (standard library only — no `pip install` needed)
- One or more local CLIs installed and authenticated on your `PATH` (or in `~/.local/bin`):
  - `agy` (Antigravity / Gemini)
  - `claude` (Claude Code)
  - `codex` (OpenAI Codex)
- *(Optional)* An [OpenRouter](https://openrouter.ai/) API key via `OPENROUTER_API_KEY` or `~/.config/council/config.json`

## Installation

Clone the repository and run `./install.sh`:

```bash
git clone https://github.com/rskwan/local-council.git
cd local-council
./install.sh
```

By default, `./install.sh`:
- Symlinks `~/.local/bin/council` → `scripts/council.py`
- Symlinks `~/.local/bin/council-ui` → `scripts/council_ui.py`
- Installs the Antigravity skill at `~/.gemini/config/skills/council/` (if `~/.gemini` exists)
- Installs the Claude Code skill at `~/.claude/skills/council/` (if `~/.claude` exists)

You can also target specific components:

```bash
./install.sh --all            # Install CLI + both Antigravity and Claude Code skills
./install.sh --cli            # Install only ~/.local/bin/council and council-ui
./install.sh --antigravity    # Install only the Antigravity skill
./install.sh --claude         # Install only the Claude Code skill
./install.sh --force          # Replace existing non-symlink files (creates .bak backups)
```

Make sure `~/.local/bin` is on your `PATH`, then verify your setup:

```bash
council --check
```

## Usage

### CLI Examples

```bash
# General Q&A (uses saved defaults, or 3 local CLIs without OpenRouter, 5 with OpenRouter)
council "Postgres JSONB vs normalized tables for user settings?"

# Use a preset or explicit model list
council --preset 3 "Compare Raft and Paxos for a small metadata store"
council --models agy,claude,codex,deepseek,kimi "Review this architecture"
council --models agy,claude,or:deepseek/deepseek-v4.1-flash "Quick check"

# Attach specific files (works for both local CLIs and OpenRouter models)
council -c design-doc.md -c schema.sql "Where are the failure modes in this design?"

# Read-only inspection of the current workspace (best with --preset 3)
council --workspace --preset 3 "What are the main architectural risks in this repo?"

# 3-stage LLM Council with anonymized peer review + open tabbed HTML report
council --peer-review --effort high --open "Design a multi-tenant rate limiter"

# Live web search (enables :online on OpenRouter)
council --web "Compare current pricing of S3 vs R2 vs B2"

# No-trace (incognito / ZDR) mode
council --no-trace --preset jp-zdr "Draft a polite follow-up email in Japanese"

# Challenge a plan, doc, or diff (structured objections, no Chairman, blind until --reveal)
council --mode challenge --blind --preset 3 -c plan.md -c schema.sql "Challenge this migration plan"
council --resolve latest --verdicts verdicts.json
council --reveal latest

# Blind host verification (hides model identities in stdout/stderr until --reveal)
council --blind --preset 3 "Review this architecture plan"
council --reveal latest

# Utility commands
council --ui                     # Launch local web UI at http://127.0.0.1:8765
council --check                  # Check local CLIs, OpenRouter key, and aliases
council --or-models deepseek     # Search live OpenRouter model IDs & pricing
council --canary                 # Verify memory/config isolation across models
council --list                   # List recent saved runs
council --show latest --open     # Open the latest run's tabbed HTML report
council --reveal latest          # Unmask model identities after a --blind run
```

### Local Web UI

```bash
council --ui
# or: council-ui 8765
```

Opens a local-only web UI (`http://127.0.0.1:8765`) where you can compose prompts, upload or reference context files, toggle models and presets, choose a Chairman synthesizer, save defaults to `~/.config/council/config.json`, watch live per-model logs, and browse past runs.

### Agent Skill (Antigravity & Claude Code)

Once installed via `./install.sh`, both agents share the same `/council` skill ([`skills/council/SKILL.md`](skills/council/SKILL.md)), symlinked into:

- **Antigravity:** `~/.gemini/config/skills/council/SKILL.md`
- **Claude Code:** `~/.claude/skills/council/SKILL.md`

The shared skill covers model/preset selection via `council --check`, PII redaction with `scripts/check_private.py`, `--no-trace` history import via `scripts/save_run.py`, and claim-checking when reporting results.

## Configuration

Optional configuration lives in `~/.config/council/config.json` (see [`examples/config.example.json`](examples/config.example.json)):

```json
{
  "openrouter_api_key": "sk-or-v1-...",
  "default_models": ["agy", "claude", "codex", "deepseek", "kimi"],
  "default_synthesizer": "claude",
  "aliases": {
    "deepseek": "deepseek/deepseek-v4.1-flash-1214",
    "grok": "x-ai/grok-4.7"
  }
}
```

- Set permissions to `chmod 600 ~/.config/council/config.json` if you store an API key there (or export `OPENROUTER_API_KEY` in your shell instead).
- Edit [`scripts/models.json`](scripts/models.json) to update built-in models, presets, effort maps, or UI comparison metadata in one place, or override `aliases` / `presets` in `~/.config/council/config.json`.
- Override any alias per run via `--<alias>-model` (generated automatically from `scripts/models.json`) or environment variables like `COUNCIL_DEEPSEEK_MODEL`.
- For `scripts/check_private.py`, create `~/.config/council/private-terms.txt` with one sensitive term per line (see [`examples/private-terms.example.txt`](examples/private-terms.example.txt)).

## Repository Layout

```text
local-council/
├── install.sh                      # Symlink installer for CLI + agent skills
├── scripts/
│   ├── models.json                 # Single source of truth for models, presets, efforts & UI metadata
│   ├── registry.py                 # Registry loader & validation shared by CLI and web UI
│   ├── council.py                  # Main CLI, MoA / LLM Council pipeline, HTML/MD reports
│   ├── challenge.py                # Challenge mode prompts, JSON validation, quote checking & ledger
│   ├── council_ui.py               # Zero-dependency local web UI (127.0.0.1)
│   ├── check_private.py            # Pre-flight PII / redaction checker
│   └── save_run.py                 # Save --no-trace JSON output into local run history
├── skills/
│   └── council/SKILL.md            # Shared /council skill for Antigravity & Claude Code
├── tests/
│   ├── test_registry.py            # Unit tests for registry and CLI/UI parity
│   ├── test_housekeeping.py        # Clean-HOME install, skill flag parity & adapter contract tests
│   └── test_challenge.py           # Challenge mode parsing, quote checking, ledger & verdict tests
└── examples/
    ├── config.example.json         # Example ~/.config/council/config.json
    └── private-terms.example.txt   # Example ~/.config/council/private-terms.txt
```

## Note on Authorship

This repository was set up and its code written by coding agents (initially Gemini / Antigravity, with other coding agents potentially used for future changes), directed and reviewed by the maintainer.

## License

[MIT](LICENSE)
