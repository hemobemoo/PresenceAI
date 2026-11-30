---
description: Run all checks and report only failures
---

Run, in order, and stop at the first group that fails:

1. `uv run ruff check .` and `uv run ruff format --check .`
2. `uv run pyright`
3. `uv run pytest -m "not slow" -q -rfE --junitxml=logs/verify/<stamp>_fast.xml 2>&1 | tee logs/verify/<stamp>_fast.log`
4. `uv run pytest tests/safety -q -rfE --junitxml=logs/verify/<stamp>_safety.xml 2>&1 | tee logs/verify/<stamp>_safety.log`
5. `uv run python scripts/check_licenses.py`

`<stamp>` is one `date +%Y%m%d-%H%M%S` for the whole run; create `logs/verify/` first (git-ignored).
Run steps 3 and 4 in bash with `set -o pipefail`, so `tee` does not hide pytest's exit code.

Every test failure must be named, even one that passes on a rerun:

- `-rfE` prints a `FAILED <test id>` / `ERROR <test id>` line for each failure, and the JUnit file
  keeps the id, the message and the traceback. Both stay in `logs/verify/` after the run.
- If a step fails, read the test ids from the log before doing anything else, and report each id
  with its message. Never rerun until it passes without first naming what failed.
- A failure that does not repeat is reported as intermittent, with its id, the log path, and the
  run's other load (for example, another suite running at the same time).

Report only failures with file and line, and a one-line proposed fix for each. Do not change code unless I ask.
