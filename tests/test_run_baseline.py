import asyncio
import csv
from datetime import datetime
from types import SimpleNamespace

import pytest

import llm_classifier
from evaluate_labels import read_labels, read_predictions, score
from llm_classifier import OpenAIClassifier
from run_baseline import (
    BaselineError,
    RecordingClient,
    classify_post,
    default_output_path,
    read_posts,
    run,
)
from text_processor import normalize_text

LABEL_SENTINEL = "GOLD-LABEL-SENTINEL"

# Two pass the real prefilter (English + Hebrew keyword), two are blocked (too short / no keyword)
PASSING_EN = "Senior Computer-Vision engineer wanted, Haifa!"
SHORT = "hi all"
NO_KEYWORD = "Frontend developer, React and TypeScript, remote position"
PASSING_HE = "דרוש מהנדס למידה עמוקה לצוות מחקר"
POSTS = [PASSING_EN, SHORT, PASSING_HE, NO_KEYWORD]


@pytest.fixture(autouse=True)
def _openai_client_must_not_be_built(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("AsyncOpenAI must not be constructed in tests")
    monkeypatch.setattr(llm_classifier, "AsyncOpenAI", refuse)


class ScriptedClient:
    """Fake OpenAI client: replies with the next scripted outcome, raising if it is an exception."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.user_messages = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.user_messages.append(kwargs["messages"][-1]["content"])
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))])


def offline_classifier(client):
    """The real OpenAIClassifier.classify logic, without building a client or loading a profile."""
    classifier = object.__new__(OpenAIClassifier)
    classifier.client = client
    classifier.system_prompt = "synthetic system prompt"
    return classifier


def write_pilot(path, texts, label_first=False):
    header = ["label", "channel", "date", "text"] if label_first else ["channel", "date", "text", "label"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, text in enumerate(texts, 1):
            cells = {"channel": f"Synthetic {i % 2}", "date": "2026-01-01 00:00", "text": text,
                     "label": f"{LABEL_SENTINEL}-{i}"}
            writer.writerow([cells[h] for h in header])
    return path


def read_output(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run_with(tmp_path, texts, outcomes, **kwargs):
    pilot = write_pilot(tmp_path / "pilot.csv", texts, **kwargs)
    output = tmp_path / "out" / "predictions.csv"
    output.parent.mkdir()
    client = ScriptedClient(outcomes)
    built = []

    def factory():
        built.append(True)
        return offline_classifier(client)

    rows = asyncio.run(run(pilot, output, classifier_factory=factory))
    return pilot, output, client, built, rows


# --- reading the pilot ---------------------------------------------------------------------

def test_read_posts_keeps_only_channel_and_text_in_record_order(tmp_path):
    pilot = write_pilot(tmp_path / "pilot.csv", ["multi\nline post", "second"])

    posts = read_posts(pilot)

    assert posts == [{"channel": "Synthetic 1", "text": "multi\nline post"},
                     {"channel": "Synthetic 0", "text": "second"}]
    assert LABEL_SENTINEL not in repr(posts)


def test_read_posts_does_not_need_a_label_column(tmp_path):
    pilot = tmp_path / "pilot.csv"
    pilot.write_text("channel,text\r\nSynthetic,some post\r\n", encoding="utf-8-sig", newline="")

    assert read_posts(pilot) == [{"channel": "Synthetic", "text": "some post"}]


def test_read_posts_numbers_records_like_the_scorer_when_blank_lines_exist(tmp_path):
    pilot = tmp_path / "pilot.csv"
    pilot.write_bytes("channel,text,label\r\nA,first,relevant\r\n\r\nB,second,borderline\r\n".encode("utf-8-sig"))

    assert [p["text"] for p in read_posts(pilot)] == ["first", "second"]
    assert len(read_posts(pilot)) == len(read_labels(pilot))


def test_read_posts_rejects_missing_text_column(tmp_path):
    pilot = tmp_path / "pilot.csv"
    pilot.write_text("channel,label\r\nSynthetic,relevant\r\n", encoding="utf-8-sig", newline="")

    with pytest.raises(BaselineError, match="text"):
        read_posts(pilot)


def test_read_posts_rejects_pilot_without_records(tmp_path):
    pilot = tmp_path / "pilot.csv"
    pilot.write_text("channel,date,text,label\r\n", encoding="utf-8-sig", newline="")

    with pytest.raises(BaselineError, match="no data records"):
        read_posts(pilot)


# --- the run -------------------------------------------------------------------------------

def test_one_output_row_per_pilot_record_in_the_same_order(tmp_path):
    _, output, _, _, rows = run_with(tmp_path, POSTS, ["relevant", "not_relevant"])

    assert read_output(output) == rows == [
        {"record": "1", "prefilter": "pass", "status": "predicted", "prediction": "relevant"},
        {"record": "2", "prefilter": "block", "status": "skipped_prefilter", "prediction": ""},
        {"record": "3", "prefilter": "pass", "status": "predicted", "prediction": "not_relevant"},
        {"record": "4", "prefilter": "block", "status": "skipped_prefilter", "prediction": ""},
    ]


def test_label_column_never_reaches_classifier_results_or_output(tmp_path):
    for label_first in (False, True):
        case = tmp_path / f"label_first_{label_first}"
        case.mkdir()
        _, output, client, _, rows = run_with(case, POSTS, ["relevant", "borderline"], label_first=label_first)

        assert LABEL_SENTINEL not in " ".join(client.user_messages)
        assert LABEL_SENTINEL not in repr(rows)
        assert LABEL_SENTINEL.encode() not in output.read_bytes()


def test_classifier_sees_the_same_normalized_text_as_the_bot(tmp_path):
    _, _, client, _, _ = run_with(tmp_path, POSTS, ["relevant", "relevant"])

    assert client.user_messages == [f'Message: "{normalize_text(PASSING_EN)}"',
                                    f'Message: "{normalize_text(PASSING_HE)}"']


def test_one_shared_classifier_instance(tmp_path):
    _, _, _, built, _ = run_with(tmp_path, POSTS, ["relevant", "relevant"])

    assert built == [True]


def test_no_classifier_built_when_nothing_passes_the_prefilter(tmp_path):
    _, output, _, built, rows = run_with(tmp_path, [SHORT, NO_KEYWORD], [])

    assert built == []
    assert [r["status"] for r in read_output(output)] == ["skipped_prefilter"] * 2


def test_pilot_is_not_modified(tmp_path):
    pilot = write_pilot(tmp_path / "pilot.csv", POSTS)
    before = pilot.read_bytes()
    output = tmp_path / "predictions.csv"

    asyncio.run(run(pilot, output, classifier_factory=lambda: offline_classifier(ScriptedClient(["relevant"] * 2))))

    assert pilot.read_bytes() == before


def test_existing_output_is_never_overwritten_and_no_classifier_is_built(tmp_path):
    pilot = write_pilot(tmp_path / "pilot.csv", POSTS)
    output = tmp_path / "predictions.csv"
    output.write_bytes(b"existing results")
    built = []

    with pytest.raises(FileExistsError):
        asyncio.run(run(pilot, output, classifier_factory=lambda: built.append(True)))

    assert output.read_bytes() == b"existing results"
    assert built == []


def test_output_inside_the_repo_is_refused(tmp_path):
    import run_baseline
    pilot = write_pilot(tmp_path / "pilot.csv", POSTS)
    inside_repo = run_baseline.REPO_ROOT / "should_not_be_created.csv"

    with pytest.raises(BaselineError, match="repository"):
        asyncio.run(run(pilot, inside_repo, classifier_factory=lambda: None))

    assert not inside_repo.exists()


def test_factory_failure_leaves_no_partial_output(tmp_path):
    pilot = write_pilot(tmp_path / "pilot.csv", POSTS)
    output = tmp_path / "predictions.csv"

    def broken_factory():
        raise FileNotFoundError("synthetic: no profile")

    with pytest.raises(FileNotFoundError):
        asyncio.run(run(pilot, output, classifier_factory=broken_factory))

    assert not output.exists()


def test_default_output_path_is_timestamped(tmp_path):
    path = default_output_path(tmp_path, datetime(2026, 12, 24, 10, 30, 5))

    assert path == tmp_path / "baseline_predictions_20261224-103005.csv"


# --- the recording wrapper -----------------------------------------------------------------

@pytest.mark.parametrize("outcome, expected", [
    (RuntimeError("synthetic outage"), ("api_error", "")),
    (None, ("empty_output", "")),
    ("", ("empty_output", "")),
    ("   ", ("empty_output", "")),
    ("Relevant.", ("invalid_output", "")),
    ("maybe", ("invalid_output", "")),
    ("not_relevant", ("predicted", "not_relevant")),   # a real negative
    (" Borderline\n", ("predicted", "borderline")),     # the classifier's own strip+lower rule
])
def test_wrapper_separates_failures_from_a_real_negative(outcome, expected):
    classifier = offline_classifier(ScriptedClient([outcome]))
    recorder = RecordingClient(classifier.client)
    classifier.client = recorder

    assert asyncio.run(classify_post(classifier, recorder, "synthetic normalized text")) == expected


@pytest.mark.parametrize("outcome", [RuntimeError("synthetic outage"), None, "Relevant."])
def test_the_unwrapped_classifier_would_report_these_failures_as_not_relevant(outcome):
    # Why the wrapper is needed: the existing classifier hides all three failure cases
    classifier = offline_classifier(ScriptedClient([outcome]))

    assert asyncio.run(classifier.classify("synthetic normalized text")) == "not_relevant"


def test_wrapper_does_not_keep_the_request():
    classifier = offline_classifier(ScriptedClient(["relevant"]))
    recorder = RecordingClient(classifier.client)
    classifier.client = recorder

    asyncio.run(classify_post(classifier, recorder, "synthetic normalized text"))

    assert "synthetic system prompt" not in repr(vars(recorder))
    assert "synthetic normalized text" not in repr(vars(recorder))


# --- runner output → scorer ----------------------------------------------------------------

def test_runner_output_is_accepted_by_the_scorer(tmp_path):
    pilot, output, _, _, _ = run_with(tmp_path, POSTS, ["relevant", RuntimeError("synthetic outage")])
    gold = tmp_path / "gold.csv"
    gold.write_text("label\r\nrelevant\r\nnot_relevant\r\nborderline\r\nnot_relevant\r\n", encoding="utf-8-sig", newline="")

    result = score(read_labels(gold), read_predictions(output))

    assert (result["correct"], result["scored"], result["total"]) == (1, 1, 4)
    assert result["unscored"] == {"skipped_prefilter": [2, 4], "api_error": [3]}


# --- providers without an OpenAI client (Claude Code): typed errors, no wrapper ------------

class RaisingClassifier:
    """Fake non-OpenAI classifier: no `client` attribute; returns a label or raises a typed error."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.texts = []

    async def classify(self, text):
        self.texts.append(text)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.mark.parametrize("outcome, expected", [
    ("not_relevant", ("predicted", "not_relevant")),
    (llm_classifier.ClassifierCallError("synthetic timeout"), ("api_error", "")),
    (llm_classifier.EmptyOutputError("synthetic empty"), ("empty_output", "")),
    (llm_classifier.InvalidOutputError("synthetic unparseable"), ("invalid_output", "")),
])
def test_classify_post_maps_typed_errors_for_non_openai_providers(outcome, expected, capsys):
    status = asyncio.run(classify_post(RaisingClassifier([outcome]), None, "synthetic normalized text"))

    assert status == expected
    assert "synthetic normalized text" not in capsys.readouterr().err


def test_run_uses_non_openai_provider_without_wrapping(tmp_path):
    pilot = write_pilot(tmp_path / "pilot.csv", POSTS)
    output = tmp_path / "predictions.csv"
    classifier = RaisingClassifier(["borderline", llm_classifier.ClassifierCallError("synthetic limit")])

    rows = asyncio.run(run(pilot, output, classifier_factory=lambda: classifier))

    assert not hasattr(classifier, "client")
    assert [(r["status"], r["prediction"]) for r in rows] == [
        ("predicted", "borderline"), ("skipped_prefilter", ""), ("api_error", ""), ("skipped_prefilter", "")]
    assert LABEL_SENTINEL not in " ".join(classifier.texts)


def test_runner_factory_uses_the_provider_setting(monkeypatch):
    import run_baseline
    monkeypatch.setattr(llm_classifier, "create_classifier", lambda: "created-by-setting")
    assert run_baseline.make_classifier() == "created-by-setting"
