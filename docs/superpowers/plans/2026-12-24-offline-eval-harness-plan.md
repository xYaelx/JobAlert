# Offline label evaluation harness — plan

Score predicted labels against hand labels from local CSVs. Offline only: no classifier, bot,
Telegram, network or config import. Test-first (test → watch it fail → implement).

New module `evaluate_labels.py` (does not import `config` or any app module):

- `VALID_LABELS = ("relevant", "borderline", "not_relevant")`; matching is exact.
- `read_labels(path, column)` — read one column with `csv.DictReader` (utf-8-sig, read-only).
  Rejects: missing file column, zero data records, blank or invalid values.
- `score(expected, predicted)` — rejects empty input, count mismatch, invalid labels on either
  side; returns correct, total, percent, and mismatches as (1-based record, expected, predicted).
- `format_report(result)` — `correct/total (pct%)` plus one line per mismatch.
- CLI: `python evaluate_labels.py --labels LABELS.csv --predictions PREDICTIONS.csv`
  (`label` column in both by default; `--prediction-column` to override).
  Errors exit with status 2 and a message naming only record numbers / column names,
  never raw cell values or post text.

Tests `tests/test_evaluate_labels.py`, temporary synthetic CSVs and fixed fake predictions:
all three labels score correctly; a deliberate mismatch gives a known score and mismatch line;
blank / invalid / missing-column / empty / count-mismatch inputs are rejected without echoing
the raw value or text; the input CSV is unchanged after reading; CLI end-to-end on temp files.

Fake predictions test the scoring code only, not model quality.
