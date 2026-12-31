---
name: council
description: >-
  Ask Gemini (agy), Claude (claude), OpenAI Codex (codex), and optional
  OpenRouter models (DeepSeek, Grok, Kimi, Qwen, GLM, Mistral, or any or:<slug>) the
  same question in parallel, inspect every individual answer, and synthesize a
  unified verdict. Use when the user asks to consult the council, ask 3 or 5
  models a question, get a multi-model second opinion, compare model responses,
  or run an MoA or LLM Council synthesis.
---

# Multi-Model Council (`agy` + `claude` + `codex` + OpenRouter)

Runs a parallel **2-stage Mixture-of-Agents (MoA)** query by default (blind
answers -> anonymized Chairman synthesis), with optional **3-stage LLM Council**
peer review (`--peer-review`) and optional read-only workspace access
(`--workspace`).

Script: [council.py](./scripts/council.py) (also installed globally as `council`
at `~/.local/bin/council`).

## Model Selection & OpenRouter

- **Default without `OPENROUTER_API_KEY`:** `agy,claude,codex` (3 local CLIs, zero extra API cost).
- **Default with `OPENROUTER_API_KEY` (or `~/.config/council/config.json`):** `agy,claude,codex,deepseek,kimi` (5 models — keeps the 3 local CLIs + Chairman synthesis free of extra API charges and calls OpenRouter only for the extra models).
- **Presets (`--preset`):**
  - `3` — `agy,claude,codex`
  - `5` — `agy,claude,codex,deepseek,kimi`
  - `fast` — `agy,claude,deepseek,kimi,mistral`
  - `asia` — `agy,claude,codex,deepseek,qwen`
  - `jp-zdr` — `agy,claude,codex,qwen-zdr,kimi`
- **OpenRouter aliases:** `deepseek` (`deepseek/deepseek-v4.1-flash-1214`), `grok` (`x-ai/grok-4.7`), `kimi` (`moonshotai/kimi-k3.2-flash`), `qwen` (`qwen/qwen4-max`), `qwen-zdr` (`qwen/qwen3.8-2.4t-a95b`), `glm` (`z-ai/glm-5.3`), `mistral` (`mistralai/mistral-5-flash`), or any arbitrary OpenRouter slug via `or:<provider/model>`. Override alias slugs via `--deepseek-model` / `--grok-model` / `--mistral-model` / etc., `COUNCIL_<ALIAS>_MODEL` env vars, or `aliases` / `default_synthesizer` in `~/.config/council/config.json`.

## Steps

1. **Choose flags based on the user's question:**
   - **General Q&A (default):** no workspace access, no web search:
     ```bash
     council "Your question here"
     ```
   - **Specific preset or model mix:**
     ```bash
     council --preset 5 "Your question"
     council --models agy,claude,codex,deepseek,kimi "Your question"
     ```
   - **Codebase / workspace question (read-only):**
     ```bash
     council --workspace --preset 3 "Your question about this repo"
     ```
     *(Note: OpenRouter API models cannot browse workspace files directly — pass key files via `--context` or use `--preset 3` for full local file inspection.)*
   - **Specific files only (works with both local CLIs and OpenRouter models):**
     ```bash
     council --context path/to/file.md "Your question"
     ```
   - **Deeper 3-stage LLM Council (adds anonymized peer review):**
     ```bash
     council --peer-review "Your question"
     ```
   - **Live web search:** add `--web` (enables `:online` on OpenRouter models as well).
   - **No-trace (incognito) mode:** add `--no-trace` (implies `--no-save`, disables Claude/Codex telemetry, deletes the temporary `agy` conversation via `agy conversations clean`, and enforces OpenRouter `data_collection: "deny"` + `zdr: true` + `allow_fallbacks: false` — failing closed on models without a ZDR endpoint such as `qwen/qwen4-max`; use `glm` + `kimi` for budget or `qwen-zdr` + `kimi` (`--preset jp-zdr`) for flagship Japanese under `--no-trace`).
   - **Tuning options:** `--effort low|medium|high|xhigh`, `--synthesizer claude|codex|agy|<or-model>|none`, `--open` (opens tabbed HTML view in browser).

2. **Execute the command:**
   - Use `--format json` if you want structured fields cleanly, or default Markdown output.
   - Because `council` spawns authenticated CLIs and/or OpenRouter HTTPS requests, run with `BypassSandbox: true` if sandboxed execution fails on CLI startup/network, and allow a generous `NotificationTimeoutSeconds` (e.g., 180–360s).

3. **Present the result clearly in chat:**
   - Show the **Synthesized Answer** first, along with the **Anonymized Key** (`Response A = ...`, `Response B = ...`, etc.) so citations map back to each model.
   - Always let the user see what **each model answered** — include each individual response inside its own clearly labeled section or collapsible `<details>` block (with latency/cost/status), and include clickable `file://` links to the saved `report.md`, `report.html`, and per-model `.md` files.

## Utility Commands

- `council --ui` — launch the local browser UI (`127.0.0.1:8765`) with a prompt box, model checklist, synthesizer dropdown, live progress, and report links.
- `council --check` — verify local CLIs, OpenRouter key status, default models, and alias mappings.
- `council --or-models [query]` — search live OpenRouter model IDs, context windows, and pricing (e.g. `council --or-models deepseek`).
- `council --canary` — verify memory isolation across the selected models.
- `council --list` — list recent saved runs in `~/.local/share/council/runs/`.
- `council --show latest --open` — open the latest run's tabbed HTML report in the browser.
