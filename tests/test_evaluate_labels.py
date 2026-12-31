import csv

import pytest

from evaluate_labels import (
    EvaluationError, VALID_LABELS, format_report, main, read_labels, read_predictions, score,
)

# Synthetic post text with a marker that must never appear in any output or error
SECRET_TEXT = "SYNTHETIC-POST-TEXT-DO-NOT-ECHO"


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def labeled_csv(path, labels):
    rows = [["Synthetic", "2026-01-01 00:00", f"{SECRET_TEXT} {i}", label] for i, label in enumerate(labels, 1)]
    return write_csv(path, ["channel", "date", "text", "label"], rows)


# --- read_labels ---------------------------------------------------------------------------

def test_read_labels_returns_all_three_labels_in_record_order(tmp_path):
    path = labeled_csv(tmp_path / "labels.csv", ["relevant", "borderline", "not_relevant"])

    assert read_labels(path) == ["relevant", "borderline", "not_relevant"]


def test_read_labels_counts_records_not_lines(tmp_path):
    # Embedded newlines in the text column must not shift record numbers
    path = write_csv(tmp_path / "labels.csv", ["text", "label"],
                     [["line 1\nline 2", "relevant"], ["single", "not_relevant"]])

    assert read_labels(path) == ["relevant", "not_relevant"]


def test_read_labels_does_not_modify_the_file(tmp_path):
    path = labeled_csv(tmp_path / "labels.csv", ["relevant", "borderline"])
    before = path.read_bytes()

    read_labels(path)

    assert path.read_bytes() == before


@pytest.mark.parametrize("bad", ["", "  ", "Relevant", "maybe", f"{SECRET_TEXT}-label"])
def test_read_labels_rejects_blank_or_invalid_without_echoing_value(tmp_path, bad):
    path = labeled_csv(tmp_path / "labels.csv", ["relevant", bad, "borderline"])

    with pytest.raises(EvaluationError) as excinfo:
        read_labels(path)

    message = str(excinfo.value)
    assert "record 2" in message
    assert SECRET_TEXT not in message
    if bad.strip():
        assert bad not in message


def test_read_labels_rejects_missing_column(tmp_path):
    path = write_csv(tmp_path / "labels.csv", ["channel", "text"], [["Synthetic", SECRET_TEXT]])

    with pytest.raises(EvaluationError, match="label"):
        read_labels(path)


def test_read_labels_rejects_file_with_no_records(tmp_path):
    path = write_csv(tmp_path / "labels.csv", ["channel", "date", "text", "label"], [])

    with pytest.raises(EvaluationError, match="no data records"):
        read_labels(path)


def test_read_labels_rejects_completely_empty_file(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_bytes(b"")

    with pytest.raises(EvaluationError):
        read_labels(path)


def test_read_labels_uses_the_requested_column(tmp_path):
    path = write_csv(tmp_path / "preds.csv", ["prediction"], [["borderline"], ["relevant"]])

    assert read_labels(path, column="prediction") == ["borderline", "relevant"]


# --- read_predictions ----------------------------------------------------------------------

PRED_HEADER = ["record", "prefilter", "status", "prediction"]


def predictions_csv(path, rows):
    """rows: (status, prediction); record numbers and prefilter filled in like the runner does."""
    return write_csv(path, PRED_HEADER, [
        [str(i), "block" if status == "skipped_prefilter" else "pass", status, pred]
        for i, (status, pred) in enumerate(rows, 1)
    ])


def predicted(*labels):
    return [("predicted", label) for label in labels]


def test_read_predictions_accepts_blank_prediction_for_skipped_and_error_rows(tmp_path):
    rows = [("predicted", "relevant"), ("skipped_prefilter", ""), ("api_error", ""),
            ("empty_output", ""), ("invalid_output", "")]
    path = predictions_csv(tmp_path / "preds.csv", rows)

    assert read_predictions(path) == rows


def test_read_predictions_does_not_modify_the_file(tmp_path):
    path = predictions_csv(tmp_path / "preds.csv", [("predicted", "borderline")])
    before = path.read_bytes()

    read_predictions(path)

    assert path.read_bytes() == before


@pytest.mark.parametrize("row, problem", [
    (("predicted", ""), "blank prediction"),
    (("predicted", SECRET_TEXT), "invalid prediction"),
    (("skipped_prefilter", "relevant"), "must be blank"),
    ((SECRET_TEXT, ""), "unknown status"),
])
def test_read_predictions_rejects_bad_rows_without_echoing_value(tmp_path, row, problem):
    path = predictions_csv(tmp_path / "preds.csv", [("predicted", "relevant"), row])

    with pytest.raises(EvaluationError) as excinfo:
        read_predictions(path)

    message = str(excinfo.value)
    assert "record 2" in message and problem in message
    assert SECRET_TEXT not in message


def test_read_predictions_rejects_misnumbered_records(tmp_path):
    path = write_csv(tmp_path / "preds.csv", PRED_HEADER,
                     [["1", "pass", "predicted", "relevant"], ["3", "pass", "predicted", "relevant"]])

    with pytest.raises(EvaluationError, match="record 2"):
        read_predictions(path)


def test_read_predictions_rejects_missing_status_column(tmp_path):
    path = write_csv(tmp_path / "preds.csv", ["record", "prediction"], [["1", "relevant"]])

    with pytest.raises(EvaluationError, match="status"):
        read_predictions(path)


def test_read_predictions_rejects_file_with_no_records(tmp_path):
    path = write_csv(tmp_path / "preds.csv", PRED_HEADER, [])

    with pytest.raises(EvaluationError, match="no data records"):
        read_predictions(path)


# --- score ---------------------------------------------------------------------------------

def test_score_all_three_labels_correct():
    result = score(list(VALID_LABELS), predicted(*VALID_LABELS))

    assert (result["correct"], result["scored"], result["total"]) == (3, 3, 3)
    assert result["percent"] == 100.0
    assert result["mismatches"] == [] and result["unscored"] == {}


def test_score_known_result_with_deliberate_mismatch():
    expected = ["relevant", "borderline", "not_relevant", "relevant"]

    result = score(expected, predicted("relevant", "not_relevant", "not_relevant", "relevant"))

    assert (result["correct"], result["scored"]) == (3, 4)
    assert result["percent"] == 75.0
    assert result["mismatches"] == [(2, "borderline", "not_relevant")]


def test_score_ignores_skipped_and_error_rows_and_reports_them():
    expected = ["relevant", "not_relevant", "borderline", "relevant", "not_relevant", "borderline"]
    predictions = [("predicted", "relevant"), ("skipped_prefilter", ""), ("predicted", "relevant"),
                   ("api_error", ""), ("skipped_prefilter", ""), ("invalid_output", "")]

    result = score(expected, predictions)

    assert (result["correct"], result["scored"], result["total"]) == (1, 2, 6)
    assert result["percent"] == 50.0
    assert result["mismatches"] == [(3, "borderline", "relevant")]
    assert result["unscored"] == {"skipped_prefilter": [2, 5], "api_error": [4], "invalid_output": [6]}


def test_score_with_no_predicted_rows_has_no_percentage():
    result = score(["relevant", "borderline"], [("skipped_prefilter", ""), ("empty_output", "")])

    assert (result["correct"], result["scored"], result["percent"]) == (0, 0, None)
    assert result["unscored"] == {"skipped_prefilter": [1], "empty_output": [2]}


def test_score_rejects_empty_input():
    with pytest.raises(EvaluationError, match="empty"):
        score([], [])


def test_score_rejects_count_mismatch():
    with pytest.raises(EvaluationError, match="3 .* 2"):
        score(["relevant", "borderline", "not_relevant"], predicted("relevant", "borderline"))


def test_score_rejects_invalid_prediction_without_echoing_value():
    with pytest.raises(EvaluationError) as excinfo:
        score(["relevant", "borderline"], [("predicted", "relevant"), ("predicted", SECRET_TEXT)])

    assert "record 2" in str(excinfo.value)
    assert SECRET_TEXT not in str(excinfo.value)


# --- report and CLI ------------------------------------------------------------------------

def test_format_report_shows_score_mismatches_and_unscored_records():
    report = format_report(score(
        ["relevant", "borderline", "not_relevant", "relevant", "borderline"],
        [("predicted", "relevant"), ("predicted", "relevant"), ("predicted", "not_relevant"),
         ("skipped_prefilter", ""), ("api_error", "")],
    ))

    assert "2/3" in report and "66.7%" in report
    assert "record 2: expected borderline, predicted relevant" in report
    assert "skipped_prefilter: 1 (records: 4)" in report
    assert "api_error: 1 (records: 5)" in report


def test_format_report_without_predicted_rows():
    report = format_report(score(["relevant"], [("skipped_prefilter", "")]))

    assert "no predicted rows" in report
    assert "skipped_prefilter: 1 (records: 1)" in report


def test_cli_scores_local_csvs_without_printing_post_text(tmp_path, capsys):
    labels = labeled_csv(tmp_path / "labels.csv", ["relevant", "borderline", "not_relevant", "relevant"])
    preds = predictions_csv(tmp_path / "preds.csv", [("predicted", "relevant"), ("predicted", "not_relevant"),
                                                     ("predicted", "not_relevant"), ("skipped_prefilter", "")])

    exit_code = main(["--labels", str(labels), "--predictions", str(preds)])

    out = capsys.readouterr()
    assert exit_code == 0
    assert "2/3" in out.out and "record 2: expected borderline, predicted not_relevant" in out.out
    assert "skipped_prefilter: 1 (records: 4)" in out.out
    assert SECRET_TEXT not in out.out + out.err


def test_cli_reports_invalid_input_with_exit_code_2_without_echoing(tmp_path, capsys):
    labels = labeled_csv(tmp_path / "labels.csv", ["relevant", ""])
    preds = predictions_csv(tmp_path / "preds.csv", predicted("relevant", "relevant"))

    exit_code = main(["--labels", str(labels), "--predictions", str(preds)])

    out = capsys.readouterr()
    assert exit_code == 2
    assert "record 2" in out.err
    assert SECRET_TEXT not in out.out + out.err
