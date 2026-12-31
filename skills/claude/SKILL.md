---
name: council
description: Ask a council of LLMs (Gemini, Claude, Codex, and OpenRouter models such as Kimi and DeepSeek) the same question in parallel, optionally have them review each other's answers anonymously, and combine the answers into one. Use when the user types /council, or asks to ask the council, get several models' opinions, get a multi-model second opinion, or cross-review something with other LLMs. Not for a second opinion from one model, or for Claude subagents.
---

# Council

`council` (in `~/.local/bin`) asks several models the same question without showing them each other's answers, then a chairman model combines them. The script is [council.py](./scripts/council.py), shared across the CLI, web UI, and agent skills: fix bugs in the shared script rather than making a second copy.

## Which models

**Use only the user's configured set**: the defaults for `agy`, `claude` and `codex`, plus the OpenRouter aliases that `council --check` lists. Don't pass `or:<slug>` or a `--*-model` override, or add an alias, unless the user asks for it.

| The user wants | Flags |
|---|---|
| Nothing in particular | none: `council --check` shows the saved default models |
| The best answer, whatever it costs | `--models agy,claude,codex,<the two strongest aliases> --effort xhigh` |
| No paid API calls | `--preset 3` (the three local CLIs) |
| Models they named | `--models a,b,c` |

On 2026-12-30 the two strongest aliases were `kimi` and `deepseek`, by the [Artificial Analysis index](https://artificialanalysis.ai/leaderboards/models). Models change often, so check again if that date is more than a month old, then update this paragraph.

`--effort max` fails on Gemini, so `xhigh` is the highest setting that works for all of them.

## Peer review

Add `--peer-review` when the user asks for it, or for a judgment call where a wrong answer is costly. Each model critiques the others' answers without knowing who wrote them, and the chairman sees the critiques. It roughly doubles the time and cost.

## Private material

A question and its attachments go to several outside companies, so check before sending:

1. If the material is about the user, their employers or other people, write an anonymized copy and send that. Replace names, contact details, links, employers, schools, product names, coworkers and issue numbers, and leave out confidential company figures. Never send credentials.
2. Run `python3 -I ~/.claude/skills/council/scripts/check_private.py FILE...` on every file you'll send, the question included. It flags emails, links and numbers, plus the names in `~/.config/council/private-terms.txt`. Add new names there.
3. Read the text once more yourself. The checker can't spot a description that gives someone away.
4. Add `--no-trace`: OpenRouter then uses only providers that keep no data, and the local tools send less telemetry. A model with no such provider fails instead of being sent the text.

## Running it

Write the question to a file, attach the material with `-c`, and run it in the background, because `xhigh` with peer review can take many minutes:

```bash
council --models agy,claude,codex,kimi,deepseek --effort xhigh --timeout 1800 --peer-review --no-trace -f question.md -c material.md --format json > run.json 2> progress.log
```

- **Every run should end up in the web UI's history,** where the user can browse it (`council --ui`, http://127.0.0.1:8765). A normal run saves itself there, in `~/.local/share/council/runs/`. A `--no-trace` run doesn't, so redirect its JSON as above, then run `python3 -I ~/.claude/skills/council/scripts/save_run.py run.json`. This only writes files locally, so it changes nothing about what the providers keep.
- `council --show latest --open` opens the newest run in the browser.
- `--workspace` lets the three local CLIs read the current folder. OpenRouter models can't, so give those files with `-c`.
- `--web` allows web search.
- Other options are in `council --help`.

In the question, give today's date, the limits that matter (length, facts that can't be invented) and the sections you want back. Leave out your own opinion and the user's past decisions unless they're hard limits, so the answers stay independent.

## Reporting back

- Check `progress.log` for a model that failed, and say so if one did.
- Lead with the combined answer. Then say where the models disagreed, with model names instead of "Response A" (`label_map` in the JSON has the key).
- Check the council's claims against the source material: models repeat each other's mistakes, and agreement isn't proof.
- Say where it contradicts something the user already decided. Don't act on its advice without their go-ahead.
- Give the cost: the sum of `cost_usd` covers OpenRouter only; the local CLIs run on the user's subscriptions.
