"""Offline scoring of baseline predictions against hand labels from local CSV files.

Reads only the requested columns, never modifies the input, and imports no
application module (no config, Telegram or classifier). Errors and reports name
record numbers, column names and statuses only, never raw cell values or post text.

Only rows with status "predicted" are scored; skipped and error rows are reported
separately with their record numbers.

Usage:
    python evaluate_labels.py --labels LABELS.csv --predictions PREDICTIONS.csv
"""
import argparse
import csv
import sys

VALID_LABELS = ("relevant", "borderline", "not_relevant")

# Baseline runner statuses; only "predicted" rows carry a prediction
STATUSES = ("predicted", "skipped_prefilter", "api_error", "empty_output", "invalid_output")
PREDICTION_COLUMNS = ("record", "status", "prediction")


class EvaluationError(ValueError):
    """Invalid evaluation input. Messages never contain raw cell values."""


def _check_labels(labels: list[str], source: str) -> None:
    for record, label in enumerate(labels, 1):
        if label not in VALID_LABELS:
            kind = "blank" if not str(label).strip() else "invalid"
            raise EvaluationError(
                f"{source}: record {record} has a {kind} label "
                f"(expected one of: {', '.join(VALID_LABELS)})"
            )


def _check_prediction(record: int, status: str, prediction: str, source: str) -> None:
    if status not in STATUSES:
        raise EvaluationError(f"{source}: record {record} has an unknown status "
                              f"(expected one of: {', '.join(STATUSES)})")
    if status == "predicted":
        if prediction not in VALID_LABELS:
            kind = "blank" if not str(prediction).strip() else "invalid"
            raise EvaluationError(f"{source}: record {record} has a {kind} prediction "
                                  f"(expected one of: {', '.join(VALID_LABELS)})")
    elif prediction != "":
        raise EvaluationError(f"{source}: record {record} prediction must be blank when status is {status}")


def _read_rows(path, columns) -> list[dict]:
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            missing = [c for c in columns if reader.fieldnames is None or c not in reader.fieldnames]
            if missing:
                raise EvaluationError(f"{path}: missing column(s): {', '.join(missing)}")
            rows = [{c: row[c] if row[c] is not None else "" for c in columns} for row in reader]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise EvaluationError(f"{path}: cannot read CSV ({type(exc).__name__})") from None
    if not rows:
        raise EvaluationError(f"{path}: no data records")
    return rows


def read_labels(path, column: str = "label") -> list[str]:
    """Return one label column of a CSV, in record order (1-based records exclude the header)."""
    labels = [row[column] for row in _read_rows(path, [column])]
    _check_labels(labels, str(path))
    return labels


def read_predictions(path) -> list[tuple[str, str]]:
    """Return (status, prediction) per record from a baseline runner output CSV."""
    predictions = []
    for record, row in enumerate(_read_rows(path, PREDICTION_COLUMNS), 1):
        if row["record"] != str(record):
            raise EvaluationError(f"{path}: record {record} is misnumbered or out of order")
        _check_prediction(record, row["status"], row["prediction"], str(path))
        predictions.append((row["status"], row["prediction"]))
    return predictions


def score(expected: list[str], predictions: list[tuple[str, str]]) -> dict:
    """Exact-match score over "predicted" rows only.

    Returns correct, scored, total, percent (None when nothing was scored),
    mismatches as (1-based record, expected, predicted), and unscored as
    {status: [records]} for skipped and error rows.
    """
    if not expected or not predictions:
        raise EvaluationError("empty input: nothing to score")
    if len(expected) != len(predictions):
        raise EvaluationError(f"count mismatch: {len(expected)} expected labels but {len(predictions)} predictions")
    _check_labels(expected, "expected")
    for record, (status, prediction) in enumerate(predictions, 1):
        _check_prediction(record, status, prediction, "predictions")

    mismatches, unscored, scored = [], {}, 0
    for record, (exp, (status, prediction)) in enumerate(zip(expected, predictions), 1):
        if status != "predicted":
            unscored.setdefault(status, []).append(record)
            continue
        scored += 1
        if prediction != exp:
            mismatches.append((record, exp, prediction))

    correct = scored - len(mismatches)
    return {
        "correct": correct,
        "scored": scored,
        "total": len(expected),
        "percent": round(100 * correct / scored, 1) if scored else None,
        "mismatches": mismatches,
        "unscored": {s: unscored[s] for s in STATUSES if s in unscored},
    }


def format_report(result: dict) -> str:
    lines = [f"Records: {result['total']} total, {result['scored']} predicted"]
    if result["scored"]:
        lines.append(f"Exact match (predicted rows only): "
                     f"{result['correct']}/{result['scored']} ({result['percent']:.1f}%)")
    else:
        lines.append("Exact match: no predicted rows to score")
    if result["mismatches"]:
        lines.append("Mismatches:")
        lines += [f"  record {record}: expected {exp}, predicted {pred}"
                  for record, exp, pred in result["mismatches"]]
    if result["unscored"]:
        lines.append("Not scored:")
        lines += [f"  {status}: {len(records)} (records: {', '.join(map(str, records))})"
                  for status, records in result["unscored"].items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score baseline predictions against hand labels (offline).")
    parser.add_argument("--labels", required=True, metavar="PATH", help="CSV with the hand labels")
    parser.add_argument("--predictions", required=True, metavar="PATH",
                        help="baseline runner output (record, status, prediction)")
    parser.add_argument("--label-column", default="label", help="hand-label column (default: label)")
    args = parser.parse_args(argv)

    try:
        expected = read_labels(args.labels, args.label_column)
        predictions = read_predictions(args.predictions)
        result = score(expected, predictions)
    except EvaluationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(format_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
