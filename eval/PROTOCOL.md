# Challenge Mode Evaluation Protocol

## Research Question

> **For reviewing a frozen plan, doc, or diff in Challenge mode, does `--preset 3` (3 distinct local CLIs) outperform running the strongest single local CLI 3 times (`S×3`) at equal call count?**

Secondary question: how much of `--preset 3`'s value is already captured by a single call of `S` (`S×1`)?

*Scope limit:* This evaluates **Challenge mode** (`--mode challenge`, no Chairman, frozen packet) on specific local CLI configurations (`agy`, `claude`, `codex`). It does not test general Q&A synthesis, `--peer-review`, or a repo-aware agent that can search files and run tests.

## Experimental Design (5 calls per packet)

For each packet in `eval/packets/<packet_id>/`, `scripts/eval_challenge.py collect` runs **5 independent Challenge-mode calls** on the exact same frozen packet:
- 3 independent runs of the strongest single CLI `S` (default: `claude`): `S1`, `S2`, `S3`
- 1 run each of the other two local CLIs: `M2` (`agy`), `M3` (`codex`)

From those 5 runs, `eval_challenge.py score` constructs three rosters offline:

| Roster | Constructed from | Calls | Answers |
| :--- | :--- | ---: | :--- |
| **`S×1`** | Average across `{S1}`, `{S2}`, `{S3}` | 1 | Is one strong reviewer enough? |
| **`S×3`** | Union of `{S1, S2, S3}` (deduplicated by `issue_id`) | 3 | Does resampling the same vendor help? |
| **`Preset 3`** | Average across `{S1,M2,M3}`, `{S2,M2,M3}`, `{S3,M2,M3}` (deduplicated by `issue_id`) | 3 | Does mixing 3 vendors beat resampling at equal call count? |

## Blinding & Single-Grader Rules

1. Run `python3 -I scripts/eval_challenge.py export-blind <batch>` before looking at raw outputs.
2. `blind_grade.json` contains **zero model names, zero `label_map`, zero `cost_usd`, and zero latencies** — objections are shuffled deterministically so you cannot infer which reviewer wrote them.
3. **Human verdicts only:** the maintainer (not Claude Code or another reviewed vendor) fills in `verdicts.json` against the source packet and `eval/ground_truth.json`. Disclose single-grader limitation in any published write-up.

## Grading Rubric

Each objection is keyed by `<packet_id>::<run_key>::<objection_id>` and receives:

- **`validity`:**
  - `confirmed` — concrete, factually accurate defect or material risk visible in the packet.
  - `refuted` — factually wrong, misreads the packet, or contradicted by the source text (even if `quote_found: true`).
  - `unresolved` — depends on information genuinely absent from the packet (not a defect in the packet itself).
  - `not_actionable` — true in theory, but trivial nitpick or generic boilerplate that wouldn't change the plan/change.
- **`issue_id` (manual root-cause grouping):**
  - If it matches a pre-verified defect in `eval/ground_truth.json`, assign that exact ID (e.g. `KNOWN-1`).
  - If it is a real *additional* confirmed issue not in `ground_truth.json`, assign a shared cluster ID (e.g. `EXTRA-1`) to every objection across runs that identifies the same underlying root cause.
  - Leave `""` for `refuted`, `unresolved`, or `not_actionable` items.
- **`severity`:** `high` | `medium` | `low` | `none`
- **`changed_decision`:** `true` if you would actually edit the plan/code because of this objection, else `false`.

## Failure Handling & Pilot Gate

- Any timeout, CLI error, or `schema_invalid` reply is recorded as a **failure** and reported per roster — it never counts as "0 objections."
- **Pilot gate (4 packets, ≤60 objections):** time your blind grading on the 4 pilot packets first. Proceed to a ~12-packet study only if grading is consistent and takes a reasonable amount of time; otherwise tighten the rubric or shrink the study.
