# Second classifier provider: Claude Code (`claude -p`, subscription login) — plan

OpenAI stays the default. Test-first; tests use fakes only (no network, no CLI process).

## Settings (`config.py`, env-overridable)
- `CLASSIFIER_PROVIDER = openai | claude_code` (default `openai`).
- `CLAUDE_CODE_MODEL` (default `sonnet` alias; the model actually used is read from the CLI's JSON).

## `llm_classifier.py`
- `parse_label(raw) -> label | None`: shared strip+lower+exact-match rule. `OpenAIClassifier` keeps its
  behaviour (`parse_label(...) or "not_relevant"`). Same `build_system_prompt` for both providers.
- Errors: `ClassifierError` → `ClassifierCallError` (timeout, launch failure, non-zero exit, unparseable
  CLI JSON, `is_error`), `EmptyOutputError`, `InvalidOutputError`. Messages never include post text.
- `ClaudeCodeClassifier.classify(text)`: argv list (no shell), post only on stdin as `Message: "<text>"`:
  `claude -p --output-format json --model M --system-prompt P --tools "" --strict-mcp-config
  --disable-slash-commands --setting-sources "" --settings {"disableAllHooks":true}
  --no-session-persistence --max-turns 1`, cwd = fresh empty temp dir, env = current env minus
  `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `CLAUDECODE` and other `CLAUDE_*` session/provider vars
  (keeps `CLAUDE_CONFIG_DIR`, `CLAUDE_CODE_OAUTH_TOKEN`), plus `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1`,
  `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`. `--bare` is NOT used: it never reads the subscription login.
  Timeout kills the process. Records models reported in `modelUsage`.
- `create_classifier(provider=None)` dispatches on the setting; `classify_with_llm` uses it.

## `run_baseline.py`
- Wrap with `RecordingClient` only when the classifier has an OpenAI `client`; otherwise map
  `ClassifierCallError`/`EmptyOutputError`/`InvalidOutputError` to api_error/empty_output/invalid_output
  and print the error text (never post text). `make_classifier` → `create_classifier()`; summary prints
  provider/model.

Verified once against CLI 2.1.187 with synthetic text: apiKeySource=none, tools=[], mcp=[], 0 skills,
no hooks, stdin-only prompt accepted.
