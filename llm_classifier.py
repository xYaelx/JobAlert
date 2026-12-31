import asyncio
import json
import os
import shutil
import tempfile
import openai
from pathlib import Path
from typing import Literal
from abc import ABC, abstractmethod
from enum import Enum
from openai import AsyncOpenAI
from config import GPT_API_KEY, CLASSIFIER_PROVIDER, CLAUDE_CODE_MODEL

# Set API key
openai.api_key = GPT_API_KEY

class LLMProvider(Enum):
    """Enumeration of supported LLM providers."""
    OPENAI = "openai"
    AZURE = "azure"
    ANTHROPIC = "anthropic"


JobLabel = Literal["relevant", "not_relevant", "borderline"]
JOB_LABELS = ("relevant", "not_relevant", "borderline")

# The candidate profile is personal, so it lives in a gitignored file read at runtime
PROFILE_PATH = Path(__file__).parent / "profile.txt"

SYSTEM_PROMPT_TEMPLATE = (
    "You are a job-post classifier for one candidate.\n"
    "Candidate profile:\n{profile}\n\n"
    "The message comes from a Telegram tech-jobs channel. It may be in Hebrew or English and "
    "has been lowercased with punctuation removed.\n"
    "Labels:\n"
    "- relevant: a job opening that fits the candidate profile (role, location and seniority).\n"
    "- borderline: a job opening that only partly fits, e.g. an adjacent role, an unclear "
    "location, or seniority slightly off from the profile.\n"
    "- not_relevant: not a job opening (questions, courses, ads, chatter), an unrelated role, "
    "a location the profile excludes, or a clear seniority mismatch.\n"
    "Respond with ONLY one word: relevant, not_relevant or borderline."
)


def load_profile(path: str | Path = PROFILE_PATH) -> str:
    """Read the candidate profile from a local text file.

    Raises:
        FileNotFoundError: if the file is missing, with setup instructions.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Candidate profile not found at {path}. "
            "Copy profile.example.txt to profile.txt and describe yourself there."
        )
    return path.read_text(encoding="utf-8").strip()


def build_system_prompt(profile: str) -> str:
    """Insert the candidate profile into the classification prompt."""
    return SYSTEM_PROMPT_TEMPLATE.format(profile=profile)


def build_user_message(text: str) -> str:
    """The user turn both providers send: the normalized post and nothing else."""
    return f'Message: "{text}"'


def parse_label(raw: str | None) -> JobLabel | None:
    """Shared output rule: the reply, stripped and lowercased, must be exactly one label."""
    if not raw:
        return None
    result = raw.strip().lower()
    return result if result in JOB_LABELS else None


class ClassifierError(Exception):
    """A classification that produced no label. Messages never contain post text."""


class ClassifierCallError(ClassifierError):
    """The call itself failed: timeout, launch failure, non-zero exit, unusable or error response."""


class EmptyOutputError(ClassifierError):
    """The model replied with nothing."""


class InvalidOutputError(ClassifierError):
    """The model replied with something other than exactly one label."""


class LLMClassifier(ABC):
    """Abstract base class for LLM-based classifiers.

    Defines the interface that all LLM classifier implementations must follow.
    """

    @abstractmethod
    async def classify(self, text: str) -> JobLabel:
        """Classify a job post against the candidate profile.

        Args:
            text: The normalized message text to classify.

        Returns:
            "relevant", "not_relevant" or "borderline".
        """
        pass

class OpenAIClassifier(LLMClassifier):
    """LLM classifier using OpenAI's GPT models (v1.0.0+ SDK)."""
    
    def __init__(self):
        # Initialize the Async client once when the classifier is created
        self.client = AsyncOpenAI(api_key=GPT_API_KEY)
        self.system_prompt = build_system_prompt(load_profile())
    
    async def classify(self, text: str) -> JobLabel:
        """Classify a job post using OpenAI GPT-4."""
        try:
            response = await self.client.chat.completions.create(
                model="gpt-6-luna",
                reasoning_effort="none",  # also what allows temperature on this model
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": build_user_message(text)}
                ],
                temperature=0,
                max_completion_tokens=5,  # labels span several tokens ("not_relevant")
            )

            # Empty or unparseable replies fall back to not_relevant (existing OpenAI behaviour)
            return parse_label(response.choices[0].message.content) or "not_relevant"

        except Exception as e:
            print(f"Error in LLM classification: {e}")
            return "not_relevant"

    def describe(self) -> str:
        return "openai (model: gpt-6-luna)"

class AnthropicClassifier(LLMClassifier):
    """LLM classifier using Anthropic's Claude models. Stub."""
    async def classify(self, text: str) -> JobLabel:
        raise NotImplementedError("Anthropic classification not yet implemented")


# Environment for the claude subprocess: never bill the API, never inherit this machine's Claude Code
# session or cloud-provider routing, and never load CLAUDE.md or auto memory
_DROPPED_ENV = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE"}
_KEPT_CLAUDE_ENV = {"CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN"}  # where the subscription login lives
_ISOLATION_ENV = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}


def claude_subprocess_env(base: dict[str, str]) -> dict[str, str]:
    env = {
        name: value for name, value in base.items()
        if name not in _DROPPED_ENV
        and not (name.startswith("CLAUDE_") and name not in _KEPT_CLAUDE_ENV)
    }
    env.update(_ISOLATION_ENV)
    return env


async def run_cli_subprocess(argv: list[str], stdin: bytes, env: dict, cwd: str, timeout: float):
    """Run argv without a shell, feed stdin, return (returncode, stdout, stderr). Kills on timeout."""
    process = await asyncio.create_subprocess_exec(
        *argv, cwd=cwd, env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(stdin), timeout)
    except BaseException:
        process.kill()
        await process.wait()
        raise
    return process.returncode, stdout, stderr


class ClaudeCodeClassifier(LLMClassifier):
    """Classifier that calls `claude -p` with the Claude subscription login (no API key).

    The post is the only user input and goes over stdin; the system prompt replaces Claude Code's.
    All tools, MCP servers, skills, hooks, settings files, CLAUDE.md and auto memory are off, and the
    process runs in a fresh empty folder. `--bare` is not used: it never reads the subscription login.
    """

    def __init__(self, system_prompt: str | None = None, executable: str | None = None,
                 model: str | None = None, timeout: float = 120, run_cli=run_cli_subprocess):
        self.system_prompt = system_prompt if system_prompt is not None else build_system_prompt(load_profile())
        self.executable = executable or shutil.which("claude")
        if not self.executable:
            raise FileNotFoundError("claude CLI not found on PATH")
        self.model = model or CLAUDE_CODE_MODEL
        self.timeout = timeout
        self.run_cli = run_cli
        self.models_seen: set[str] = set()

    def build_argv(self) -> list[str]:
        return [
            self.executable, "-p",
            "--output-format", "json",
            "--model", self.model,
            "--system-prompt", self.system_prompt,
            "--tools", "",                       # no built-in tools
            "--strict-mcp-config",               # no MCP servers
            "--disable-slash-commands",          # no skills or commands
            "--setting-sources", "",             # no user/project/local settings files
            "--settings", json.dumps({"disableAllHooks": True}),
            "--no-session-persistence",
            "--max-turns", "1",
        ]

    async def classify(self, text: str) -> JobLabel:
        stdin = build_user_message(text).encode("utf-8")
        env = claude_subprocess_env(dict(os.environ))
        with tempfile.TemporaryDirectory(prefix="jobalert-claude-") as cwd:
            try:
                returncode, stdout, stderr = await self.run_cli(self.build_argv(), stdin, env, cwd, self.timeout)
            except (TimeoutError, asyncio.TimeoutError):
                raise ClassifierCallError(f"claude -p timed out after {self.timeout}s") from None
            except OSError as exc:
                raise ClassifierCallError(f"claude -p could not start ({type(exc).__name__})") from None

        if returncode != 0:
            detail = stderr.decode("utf-8", "replace").strip()[-300:]
            raise ClassifierCallError(f"claude -p exited with code {returncode}: {detail}")
        try:
            payload = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ClassifierCallError("claude -p returned output that is not JSON") from None
        if not isinstance(payload, dict):
            raise ClassifierCallError("claude -p returned unexpected JSON")
        self.models_seen.update((payload.get("modelUsage") or {}).keys())
        result = payload.get("result")
        if payload.get("is_error"):
            raise ClassifierCallError(f"claude -p reported an error: {str(result)[:300]}")
        if result is None or not str(result).strip():
            raise EmptyOutputError("claude -p returned an empty reply")
        label = parse_label(str(result))
        if label is None:
            raise InvalidOutputError(f"claude -p reply is not one of the labels ({len(str(result))} chars)")
        return label

    def describe(self) -> str:
        seen = ", ".join(sorted(self.models_seen)) or "none reported yet"
        return f"claude_code (requested model: {self.model}; models reported by the CLI: {seen})"


PROVIDERS = ("openai", "claude_code")


def create_classifier(provider: str | None = None) -> LLMClassifier:
    """Build the classifier named by CLASSIFIER_PROVIDER (default "openai")."""
    provider = provider or CLASSIFIER_PROVIDER
    if provider == "openai":
        return OpenAIClassifier()
    if provider == "claude_code":
        return ClaudeCodeClassifier()
    raise ValueError(f"unknown CLASSIFIER_PROVIDER (expected one of: {', '.join(PROVIDERS)})")


async def classify_with_llm(text: str) -> JobLabel:
    """
    Convenience function.
    Note: For production efficiency, you might want to reuse a
    single classifier instance rather than creating a new one per request.
    """
    classifier = create_classifier()
    return await classifier.classify(text)