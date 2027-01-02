# Challenge Mode Evaluation Protocol

## Research Question

> **For frozen plans and design docs in Challenge mode, does a 3-vendor roster (`--preset 3`) recover more known material defects than three runs of the incumbent (`S×3`) — or one thorough 9-objection run of the incumbent (`S×1 (9-obj)`) — and at what review burden?**

*Domain & scope:* The main study focuses on **plans and design docs** (diffs are a separate later track where a repo-aware agent is the real baseline). This compares specific local CLI configurations (`claude`, `agy`, `codex`) within Challenge mode; it does not claim equal compute/tokens (see *PACE*, arXiv:2611.17610), nor does it test Chairman synthesis, `--peer-review`, or free-form review.

## Experimental Design (6 calls per packet)

For each packet in `eval/packets/<packet_id>/`, `scripts/eval_challenge.py collect` runs **6 independent Challenge-mode calls** on the exact same frozen packet:
- 3 independent runs of the **incumbent** local CLI `S` (default: `claude`, max 3 objections): `S1`, `S2`, `S3`
- 1 high-effort run of `S` allowed up to **9 objections** (`--max-objections 9 --effort high`): `S9`
- 1 run each of the other two local CLIs (max 3 objections): `M2` (`agy`), `M3` (`codex`)

From those 6 runs, `eval_challenge.py score` constructs four rosters offline:

| Roster | Constructed from | Calls / Max Slots | Answers |
| :--- | :--- | ---: | :--- |
| **`S×1`** | Average across `{S1}`, `{S2}`, `{S3}` | 1 / 3 | Is one standard review enough? |
| **`S×1 (9-obj)`** | `{S9}` (high effort, max 9 objections) | 1 / 9 | Does one thorough 9-slot review beat 3 calls? |
| **`S×3`** | Union of `{S1, S2, S3}` (deduplicated by `issue_id`) | 3 / 9 | Does resampling the incumbent help? |
| **`Preset 3`** | Average across `{S1,M2,M3}`, `{S2,M2,M3}`, `{S3,M2,M3}` | 3 / 9 | Does mixing 3 vendors beat resampling at equal call/slot count? |

*Analysis note:* Never treat the 3 `Preset 3` combinations on the same packet as independent samples — compute **one paired difference per packet** (`Preset 3 − S×3`) and summarize across packets.

## Identity-Masked Grading Order & Rubric

1. Run `python3 -I scripts/eval_challenge.py export-blind <batch>`.
2. `blind_grade.json` assigns **fully opaque item IDs (`ITEM-001`, …)** in shuffled order with **zero model names, zero slot names, zero `run_key`s, zero `cost_usd`, and zero latencies**. (We call this *identity-masked* rather than perfectly blind, since writing style can still leak.)
3. **Strict grading order (human grader only — not a reviewed LLM):**
   - Judge `validity` against the packet **without looking at `eval/ground_truth.json`**.
   - Cluster **all** objections by root cause (`issue_id`) — including repeated false alarms (e.g. `FA-1`) so duplicate false alarms are countable.
   - Freeze `verdicts.json`, then match confirmed cluster IDs to `KNOWN-*` defects in `eval/ground_truth.json` and run `score`.
4. **Verdict precedence** (when borderline): `refuted` → `unresolved` → `not_actionable` → `confirmed`.
   - `confirmed`: concrete, factually accurate defect or omission visible in the packet.
   - `refuted`: factually wrong or contradicted by the packet (even when `quote_found: true`).
   - `unresolved`: depends on information genuinely absent from the packet.
   - `not_actionable`: true in theory, but trivial nitpick or generic boilerplate.

## Metrics Reported

- **Primary:** Recall of pre-registered medium/high-severity known defects (averaged over packets containing known defects) + paired per-packet difference (`Preset 3 − S×3`).
- **Always reported alongside:** Extra confirmed issues, raw & unique-cluster false alarms, **`quote_found: true` but `refuted`** count (tests quote-checking vs. truth), `context_requests` count, failures (`schema_invalid` / CLI error), decision-changing packets, and human grading time.

## Pilot Gate

Run 4 pilot packets first (≤60–72 objections) and time your grading. Revise/freeze this protocol before running a ~16-packet main study (balanced by which model authored each plan).
