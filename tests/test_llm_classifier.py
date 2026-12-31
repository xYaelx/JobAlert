from pathlib import Path

import pytest
import llm_classifier
from llm_classifier import load_profile, build_system_prompt, JOB_LABELS, SYSTEM_PROMPT_TEMPLATE

real_load_profile = load_profile


def test_load_profile_reads_file(tmp_path):
    profile_file = tmp_path / "profile.txt"
    profile_file.write_text("  NLP engineer, 4 years, Berlin  \n", encoding="utf-8")
    assert load_profile(profile_file) == "NLP engineer, 4 years, Berlin"


def test_load_profile_missing_file_points_to_example(tmp_path):
    with pytest.raises(FileNotFoundError, match="profile.example.txt"):
        load_profile(tmp_path / "profile.txt")


def test_example_profile_is_loadable():
    assert load_profile(Path(__file__).resolve().parent.parent / "profile.example.txt")


def test_system_prompt_includes_profile_and_labels():
    prompt = build_system_prompt("NLP engineer, 4 years, Berlin")
    assert "NLP engineer, 4 years, Berlin" in prompt
    for label in JOB_LABELS:
        assert label in prompt


# Clearly synthetic profile for tests; not anyone's real data
SYNTHETIC_PROFILE = (
    "Role: SYNTHETIC TEST PERSONA - underwater basket-weaving vision engineer\n"
    "Experience: 42 years of Fortran 77\n"
    "Location: Atlantis (remote from the Moon)"
)


def test_classifier_loads_profile_at_runtime(tmp_path, monkeypatch):
    profile_file = tmp_path / "profile.txt"
    profile_file.write_text(SYNTHETIC_PROFILE, encoding="utf-8")
    monkeypatch.setattr(llm_classifier, "load_profile", lambda: real_load_profile(profile_file))
    monkeypatch.setattr(llm_classifier, "GPT_API_KEY", "test-key-not-real")

    classifier = llm_classifier.OpenAIClassifier()

    assert SYNTHETIC_PROFILE in classifier.system_prompt


class RecordingFakeClient:
    """Fake AsyncOpenAI: records create() kwargs and replies with a fixed label. No network."""

    def __init__(self, reply):
        from types import SimpleNamespace
        self.calls = []
        self._reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        from types import SimpleNamespace
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))])


def offline_classifier(client):
    classifier = object.__new__(llm_classifier.OpenAIClassifier)  # no real client, no profile file
    classifier.client = client
    classifier.system_prompt = "synthetic system prompt"
    return classifier


def test_classify_calls_gpt_6_luna_with_no_reasoning_and_completion_token_cap():
    import asyncio
    client = RecordingFakeClient("borderline")

    label = asyncio.run(offline_classifier(client).classify("synthetic post text"))

    assert label == "borderline"
    assert client.calls == [{
        "model": "gpt-6-luna",
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": "synthetic system prompt"},
            {"role": "user", "content": 'Message: "synthetic post text"'},
        ],
        "temperature": 0,
        "max_completion_tokens": 5,
    }]


def test_profile_appears_only_at_the_template_placeholder():
    # The tracked template must not hard-code profile details; the profile
    # supplied at runtime is inserted only where {profile} stands
    prompt = build_system_prompt(SYNTHETIC_PROFILE)
    assert SYSTEM_PROMPT_TEMPLATE.count("{profile}") == 1
    assert prompt.replace(SYNTHETIC_PROFILE, "{profile}") == SYSTEM_PROMPT_TEMPLATE
    profile_section = SYSTEM_PROMPT_TEMPLATE.split("Candidate profile:\n", 1)[1].split("\n\n", 1)[0]
    assert profile_section == "{profile}"


# --- shared parsing and provider setting ---------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("relevant", "relevant"), (" Borderline\n", "borderline"), ("NOT_RELEVANT", "not_relevant"),
    (None, None), ("", None), ("   ", None), ("Relevant.", None), ("maybe", None),
])
def test_parse_label_is_the_shared_rule(raw, expected):
    assert llm_classifier.parse_label(raw) == expected


@pytest.mark.parametrize("reply", [None, "", "maybe"])
def test_openai_keeps_its_not_relevant_fallback(reply):
    import asyncio
    assert asyncio.run(offline_classifier(RecordingFakeClient(reply)).classify("post")) == "not_relevant"


def test_provider_setting_defaults_to_openai():
    import config
    assert config.CLASSIFIER_PROVIDER == "openai"


@pytest.mark.parametrize("provider, expected", [("openai", "OpenAIClassifier"), ("claude_code", "ClaudeCodeClassifier")])
def test_create_classifier_dispatches_on_provider(monkeypatch, provider, expected):
    monkeypatch.setattr(llm_classifier, "OpenAIClassifier", lambda: "OpenAIClassifier")
    monkeypatch.setattr(llm_classifier, "ClaudeCodeClassifier", lambda: "ClaudeCodeClassifier")
    assert llm_classifier.create_classifier(provider) == expected


def test_create_classifier_uses_the_setting_by_default(monkeypatch):
    monkeypatch.setattr(llm_classifier, "CLASSIFIER_PROVIDER", "claude_code")
    monkeypatch.setattr(llm_classifier, "ClaudeCodeClassifier", lambda: "ClaudeCodeClassifier")
    assert llm_classifier.create_classifier() == "ClaudeCodeClassifier"


def test_create_classifier_rejects_unknown_provider():
    with pytest.raises(ValueError, match="CLASSIFIER_PROVIDER"):
        llm_classifier.create_classifier("someone_else")


# --- Claude Code provider (fake CLI runner; no process is ever started) --------------------

import json
import os
from pathlib import Path as _Path

SYSTEM = "synthetic system prompt"
POST = "synthetic post: דרוש מהנדס למידה עמוקה"


class FakeCli:
    """Records each would-be CLI call and returns a scripted (returncode, stdout, stderr) or raises."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    async def __call__(self, argv, stdin, env, cwd, timeout):
        self.calls.append({"argv": argv, "stdin": stdin, "env": dict(env), "cwd": cwd,
                           "cwd_entries": os.listdir(cwd), "timeout": timeout})
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def cli_json(result, is_error=False, models=("claude-test-model",)):
    payload = {"type": "result", "subtype": "success", "is_error": is_error, "result": result,
               "modelUsage": {m: {} for m in models}}
    return (0, json.dumps(payload).encode(), b"")


def claude_classifier(fake, **kwargs):
    return llm_classifier.ClaudeCodeClassifier(system_prompt=SYSTEM, executable="claude-fake",
                                               model="sonnet", timeout=30, run_cli=fake, **kwargs)


def classify(classifier, text=POST):
    import asyncio
    return asyncio.run(classifier.classify(text))


def test_claude_code_classifier_construction_starts_no_process():
    fake = FakeCli(cli_json("relevant"))
    claude_classifier(fake)
    assert fake.calls == []


def test_claude_code_passes_post_only_on_stdin_with_isolation_flags():
    fake = FakeCli(cli_json("relevant"))

    assert classify(claude_classifier(fake)) == "relevant"

    call = fake.calls[0]
    argv = call["argv"]
    assert argv[0] == "claude-fake" and "-p" in argv
    assert call["stdin"] == f'Message: "{POST}"'.encode("utf-8")
    assert not any(POST in arg or "synthetic post" in arg for arg in argv)  # never on the command line
    pairs = {argv[i]: argv[i + 1] for i in range(1, len(argv) - 1) if argv[i].startswith("--")}
    assert pairs["--output-format"] == "json"
    assert pairs["--model"] == "sonnet"
    assert pairs["--system-prompt"] == SYSTEM
    assert pairs["--tools"] == ""
    assert pairs["--setting-sources"] == ""
    assert json.loads(pairs["--settings"]) == {"disableAllHooks": True}
    assert pairs["--max-turns"] == "1"
    for flag in ("--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in argv
    assert "--bare" not in argv  # bare mode never uses the subscription login
    assert call["timeout"] == 30


def test_claude_code_runs_in_an_empty_temp_folder_outside_the_repo():
    fake = FakeCli(cli_json("relevant"))
    classify(claude_classifier(fake))

    call = fake.calls[0]
    repo = _Path(llm_classifier.__file__).resolve().parent
    assert call["cwd_entries"] == []
    assert not _Path(call["cwd"]).resolve().is_relative_to(repo)
    assert not os.path.exists(call["cwd"])  # removed afterwards


def test_claude_code_env_drops_api_billing_and_session_vars(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_SESSION_ID",
                 "CLAUDE_CODE_USE_BEDROCK"):
        monkeypatch.setenv(name, "dummy-value-for-test")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "keep-me")
    fake = FakeCli(cli_json("relevant"))

    classify(claude_classifier(fake))

    env = fake.calls[0]["env"]
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_SESSION_ID",
                 "CLAUDE_CODE_USE_BEDROCK"):
        assert name not in env
    assert env["CLAUDE_CONFIG_DIR"] == "keep-me"
    assert env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert "ANTHROPIC_API_KEY" in os.environ  # the parent environment is not modified


def test_claude_code_uses_the_shared_parsing_and_records_the_model():
    classifier = claude_classifier(FakeCli(cli_json(" Borderline\n", models=("claude-x-1",))))

    assert classify(classifier) == "borderline"
    assert classifier.models_seen == {"claude-x-1"}


@pytest.mark.parametrize("outcome, error", [
    (TimeoutError(), "ClassifierCallError"),
    (FileNotFoundError("no claude"), "ClassifierCallError"),
    ((1, b"", b"synthetic failure"), "ClassifierCallError"),
    ((0, b"not json", b""), "ClassifierCallError"),
    (cli_json("synthetic usage limit reached", is_error=True), "ClassifierCallError"),
    (cli_json(""), "EmptyOutputError"),
    (cli_json("   "), "EmptyOutputError"),
    (cli_json(None), "EmptyOutputError"),
    (cli_json("maybe"), "InvalidOutputError"),
    (cli_json("Relevant."), "InvalidOutputError"),
])
def test_claude_code_failures_raise_instead_of_returning_not_relevant(outcome, error):
    classifier = claude_classifier(FakeCli(outcome))

    with pytest.raises(llm_classifier.ClassifierError) as excinfo:
        classify(classifier)

    assert type(excinfo.value).__name__ == error
    assert "synthetic post" not in str(excinfo.value)
