# Five-post baseline runner + scorer statuses — plan

Run the existing prefilter and classifier over the pilot CSV without the bot, then score offline.
Test-first (test → watch it fail → implement). No network in tests; the OpenAI client is never built.

## Runner `run_baseline.py` (repo root, not under tests/)

- `read_posts(pilot)`: `csv.reader`, keeps only the `channel` and `text` cells per record; the label
  cell is discarded as the row is parsed and is never stored, returned, passed on or written.
- Per record: real `normalize_text` → real `needs_llm_decision`. No dedup, no `messages_cache.db`.
- Prefilter pass → one shared classifier instance (built once, only if some record passes), whose
  `client` is replaced by `RecordingClient`: forwards `chat.completions.create` unchanged and records
  only whether it raised and the raw reply content (not the request, which holds the profile).
- Status from the recording, not from the classifier's fallback label:
  raised (or no request made) → `api_error`; empty/whitespace reply → `empty_output`;
  reply not exactly a label after strip+lower (the classifier's own rule) → `invalid_output`;
  otherwise `predicted` with the classifier's label. Blocked → `skipped_prefilter`.
- Output: one row per pilot record, same order: `record, prefilter, status, prediction`
  (prediction blank unless `predicted`). File `baseline_predictions_YYYYMMDD-HHMMSS.csv` in
  `--output-dir` (default `Path.home() / "Documents" / "JobAlert-eval"`), opened with mode `"x"` before the
  classifier is built; refused inside the repo or at the pilot path; rows flushed as written.
- Prints counts per status and the output path only, never post text.

## Scorer `evaluate_labels.py`

- `STATUSES` defined here (no app imports); runner imports it.
- `read_predictions(path)`: requires `record, status, prediction`; records numbered 1..n in order;
  known status; prediction a valid label iff `predicted`, blank otherwise. Blank is no longer an error
  for non-predicted rows.
- `score(expected, predictions)`: counts must match; scores only `predicted` rows; returns
  correct/scored/total/percent (None when nothing scored), mismatches, and unscored records per status.
- Report: score over predicted rows, mismatches, then `status: count (records: …)`.

## Tests

Runner: order/count match pilot; label sentinel never reaches classifier, results or output; real
`OpenAIClassifier.classify` with a scripted fake client shows raise/empty/unparseable map to the three
error statuses while a real `not_relevant` stays `predicted`; one shared instance; existing output not
overwritten and factory never called; repo/pilot output refused; pilot unchanged; runner output is
accepted by the scorer. Scorer: skipped/error rows excluded and reported; schema/numbering/status
validation without echoing values. `AsyncOpenAI` is patched to fail if constructed.
