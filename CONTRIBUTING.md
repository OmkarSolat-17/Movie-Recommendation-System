# Contributing

1. Follow the isolated setup in README.md. Keep private data, large artifacts,
   generated reports and environments out of version control.
2. Add a regression test for each behavior change. Fit models only on training
   interactions; never use evaluation ratings as features or tune on test metrics.
3. Preserve original IDs at public interfaces and explicit mappings internally.
4. Run `ruff check .`, `ruff format --check .` and `pytest -q` before opening a PR.
   State which commands actually ran and which datasets were used. Do not label
   synthetic smoke-test scores as MovieLens results.
5. Explain protocol or metric denominator changes in documentation. Use a separate
   validation split for future hyperparameter searches.

Runtime dependency ranges are declared in `pyproject.toml`; `requirements-dev.lock`
pins the test/lint environment used by CI. This repository does not maintain a
separate `requirements.txt`. For dependency changes, update the declared ranges and
lock deliberately, check that the pins satisfy project constraints, and run the CI
Python matrix. Do not replace the lock with an unreviewed `pip freeze` from a
mismatched interpreter or platform.

The current repository license is MIT; the older note claiming otherwise was stale.
See [LICENSE](LICENSE). MovieLens and other dataset terms are separate from the
software license.
