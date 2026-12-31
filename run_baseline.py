"""Five-post baseline: run the bot's real prefilter and classifier over a pilot CSV, offline from the bot.

- Reads only the "channel" and "text" cells of each pilot record. The label cell is discarded
  as each row is parsed: it is never stored, passed to the classifier, or written.
- Uses the real normalize_text and needs_llm_decision. Deduplication is skipped entirely,
  so messages_cache.db is never opened.
- Posts that pass the prefilter go to one shared OpenAIClassifier, whose client is wrapped by
  RecordingClient so API errors, empty replies and unparseable replies are not mistaken for
  the classifier's not_relevant fallback.
- Writes one row per pilot record, in pilot order, to a new timestamped CSV (never overwritten,
  never inside the repository, never the pilot). Prints only counts and the output path.

Usage (makes real API calls for posts that pass the prefilter):
    python run_baseline.py --pilot PILOT.csv [--output-dir DIR]
"""
import argparse
import asyncio
import csv
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from evaluate_labels import STATUSES, VALID_LABELS
from text_processor import needs_llm_decision, normalize_text

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = Path.home() / "Documents" / "JobAlert-eval"
OUTPUT_COLUMNS = ["record", "prefilter", "status", "prediction"]


class BaselineError(Exception):
    """Invalid baseline input or output location. Messages never contain post text."""


def read_posts(path) -> list[dict]:
    """Return {"channel", "text"} per pilot record, in order. Other cells are discarded unread."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None) or []
        missing = [c for c in ("channel", "text") if c not in header]
        if missing:
            raise BaselineError(f"{path}: missing column(s): {', '.join(missing)}")
        channel_i, text_i = header.index("channel"), header.index("text")
        posts = [
            {"channel": row[channel_i] if channel_i < len(row) else "",
             "text": row[text_i] if text_i < len(row) else ""}
            for row in reader
            if row  # skip blank lines exactly like csv.DictReader, so record numbers match the scorer
        ]
    if not posts:
        raise BaselineError(f"{path}: no data records")
    return posts


class RecordingClient:
    """Forwards chat.completions.create unchanged; records only whether it raised and the raw reply.

    The request itself (system prompt with the profile, post text) is not kept.
    """

    def __init__(self, inner):
        self._inner = inner
        self.last = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def reset(self) -> None:
        self.last = None

    async def _create(self, **kwargs):
        self.last = SimpleNamespace(error=None, content=None)
        try:
            response = await self._inner.chat.completions.create(**kwargs)
        except Exception as exc:
            self.last.error = type(exc).__name__
            raise  # the classifier handles it exactly as it would without the wrapper
        try:
            self.last.content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError):
            self.last.content = None
        return response


async def classify_post(classifier, recorder: RecordingClient | None, text: str) -> tuple[str, str]:
    """Return (status, prediction) for one normalized post; prediction is blank unless predicted.

    With a recorder (OpenAI), status comes from the recorded raw reply. Without one (providers that
    raise typed errors, e.g. Claude Code), the error type decides and its message is printed.
    """
    if recorder is None:
        from llm_classifier import ClassifierCallError, EmptyOutputError, InvalidOutputError
        try:
            return "predicted", await classifier.classify(text)
        except (ClassifierCallError, EmptyOutputError, InvalidOutputError) as exc:
            print(f"classifier error ({type(exc).__name__}): {exc}", file=sys.stderr)
            status = {ClassifierCallError: "api_error", EmptyOutputError: "empty_output",
                      InvalidOutputError: "invalid_output"}[type(exc)]
            return status, ""
    recorder.reset()
    label = await classifier.classify(text)
    call = recorder.last
    if call is None or call.error is not None:
        return "api_error", ""
    if call.content is None or not call.content.strip():
        return "empty_output", ""
    if call.content.strip().lower() not in VALID_LABELS:  # the classifier's own acceptance rule
        return "invalid_output", ""
    return "predicted", label


def make_classifier():
    import llm_classifier  # imported only for a real run
    return llm_classifier.create_classifier()  # provider from CLASSIFIER_PROVIDER


def default_output_path(output_dir, now: datetime) -> Path:
    return Path(output_dir) / f"baseline_predictions_{now:%Y%m%d-%H%M%S}.csv"


def _check_output_location(pilot: Path, output: Path) -> None:
    if output == pilot:
        raise BaselineError("output path is the pilot file; refusing to write to it")
    if output.is_relative_to(REPO_ROOT):
        raise BaselineError("output path is inside the repository; choose a folder outside it")


async def run(pilot_path, output_path, classifier_factory=make_classifier) -> list[dict]:
    pilot, output = Path(pilot_path).resolve(), Path(output_path).resolve()
    _check_output_location(pilot, output)
    posts = read_posts(pilot)
    texts = [normalize_text(post["text"]) for post in posts]
    passes = [needs_llm_decision(text)["needs_llm"] for text in texts]

    rows = []
    with open(output, "x", encoding="utf-8-sig", newline="") as f:  # fails if the file exists
        try:
            classifier = classifier_factory() if any(passes) else None
        except BaseException:
            f.close()
            output.unlink()  # remove only the empty file this call just created
            raise
        recorder = None
        if classifier is not None and hasattr(classifier, "client"):  # OpenAI: record raw replies
            recorder = RecordingClient(classifier.client)
            classifier.client = recorder

        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for record, (text, passed) in enumerate(zip(texts, passes), 1):
            if passed:
                status, prediction = await classify_post(classifier, recorder, text)
            else:
                status, prediction = "skipped_prefilter", ""
            assert status in STATUSES
            row = {"record": str(record), "prefilter": "pass" if passed else "block",
                   "status": status, "prediction": prediction}
            writer.writerow(row)
            f.flush()  # keep finished rows if a later call fails
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the existing prefilter + classifier over a pilot CSV.")
    parser.add_argument("--pilot", required=True, metavar="PATH", help="pilot CSV (channel and text columns are read)")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), metavar="DIR",
                        help=f"existing folder for the results (default: {DEFAULT_OUTPUT_DIR})")
    args = parser.parse_args(argv)

    output = default_output_path(args.output_dir, datetime.now())
    built = []

    def factory():
        built.append(make_classifier())
        return built[0]

    try:
        rows = asyncio.run(run(args.pilot, output, classifier_factory=factory))
    except FileExistsError:
        print(f"error: {output} already exists; not overwriting it", file=sys.stderr)
        return 2
    except BaselineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    counts = Counter(row["status"] for row in rows)
    print(f"Wrote {len(rows)} records to {output}")
    if built and hasattr(built[0], "describe"):
        print(f"Classifier: {built[0].describe()}")
    for status in STATUSES:
        if counts[status]:
            print(f"  {status}: {counts[status]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
