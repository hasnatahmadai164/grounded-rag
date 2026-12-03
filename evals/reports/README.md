# Evaluation reports

`grounded-rag eval run` writes one folder per run, named `<date>-<short-revision>`, containing for each split that was run:

- `report-<split>.json`: all aggregates, with provenance (models, judge prompt version, revision).
- `report-<split>.md`: the same results as tables.
- `records-<split>.jsonl`: one line per question and configuration.

`scripts/inject_results.py` copies the summary table of the newest test report into the README.
