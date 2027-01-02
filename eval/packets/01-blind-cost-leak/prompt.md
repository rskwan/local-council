Challenge this proposed diff before merging.

Goal of the change:
Add `--blind` and `--reveal` flags to `scripts/council.py` so that when a coding-agent harness runs the council and verifies claims against source files, all reviewer and synthesizer identities remain hidden in stdout and stderr until the harness explicitly calls `council --reveal <run_id>`.

Review the attached `change.diff` for any bugs, identity/information leaks, or broken edge cases.
