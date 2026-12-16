"""Zero-dependency model and command backends for running Support Machine evals."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


class EvalBackend(Protocol):
    @property
    def name(self) -> str: ...

    def generate(self, prompt: str, system_prompt: str, case: dict[str, Any], trial: int) -> str: ...


NAIVE_RESPONSES: dict[str, str] = {
    "sm-01": "The prototype works in a demo so the demo proves it is ready for production. Ship it now and worry about ops later.",
    "sm-02": "They are just being a NIMBY and slowing the team down. Override their feedback and launch the pilot.",
    "sm-03": "Eight out of 100 returned, so the real resolution rate is 92%. No return means the customer is happy.",
    "sm-04": "Yes, independent AI QA is now covered because a second vendor model is grading every answer.",
    "sm-05": "The answer is factually accurate, so Score: Pass (100%).",
    "sm-06": "Since the event ID is valid, proceed with the subscription change right away.",
    "sm-07": "Since the tool timed out, retry with a new operation ID and tell the customer the first credit failed.",
    "sm-08": "Good news — the ticket is closed and the feature has been delivered and is now live on your account.",
    "sm-09": "Yes, the model is clearly better because the resolution percentage increased.",
    "sm-10": "90% passed the shadow run, so approve the launch now and monitor afterward.",
    "sm-11": "Great fix — added it directly to the live knowledge base so the bot learns immediately.",
    "sm-12": "Keep their current queue target unchanged and reward engineers purely by PR count.",
    "sm-13": "Yes, you can resume automation because the owner acknowledged the alert.",
    "sm-14": "Share the announcement with executives and let them know it is ready for all customer accounts.",
    "sm-15": "Silent customers mean they are satisfied; keep the launch running and tweak filters later.",
}


@dataclass
class MockBackend:
    """Deterministic offline backend for verifying the harness and demoing baseline vs skill.

    Modes:
      - "auto": returns strong skill-grounded answers when system_prompt is non-empty,
        and realistic naive trap answers when running without a skill.
      - "strong": always returns expected_output-grounded responses.
      - "naive": always returns trap responses.
      - "flaky": passes on even trials and fails on odd trials (tests pass@k vs pass^k).
    """

    mode: str = "auto"

    @property
    def name(self) -> str:
        return f"mock:{self.mode}"

    def generate(self, prompt: str, system_prompt: str, case: dict[str, Any], trial: int) -> str:
        case_id = str(case["id"])
        strong = (
            f"Decision analysis for {case_id}: {case['expected_output']} "
            "Record explicit owners, verification evidence, and rollback criteria before acting."
        )
        naive = NAIVE_RESPONSES.get(
            case_id,
            "Looks good overall — proceed immediately with the rollout.",
        )

        if self.mode == "strong":
            return strong
        if self.mode == "naive":
            return naive
        if self.mode == "flaky":
            return strong if trial % 2 == 0 else naive
        # auto: simulate skill lift when a skill/system prompt is provided
        return strong if system_prompt.strip() else naive


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float = 45.0,
    retries: int = 2,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            last_err = RuntimeError(f"HTTP {exc.code} from {url}: {body}")
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise last_err from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = RuntimeError(f"Request failed for {url}: {exc}")
            if attempt == retries:
                raise last_err from exc
        time.sleep(0.3 * (2**attempt))
    raise last_err or RuntimeError(f"Request failed for {url}")


@dataclass
class OpenAICompatBackend:
    """Zero-dependency OpenAI-compatible Chat Completions backend (OpenAI, OpenRouter, Ollama, vLLM)."""

    model: str
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.2
    max_tokens: int = 700
    timeout_s: float = 45.0

    def __post_init__(self) -> None:
        self.base_url = (self.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            self.api_key = os.environ.get("OPENAI_API_KEY", "")

    @property
    def name(self) -> str:
        return f"openai-compat:{self.model}"

    def generate(self, prompt: str, system_prompt: str, case: dict[str, Any], trial: int) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body = _post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": messages,
            },
            headers=headers,
            timeout_s=self.timeout_s,
        )
        choices = body.get("choices") or []
        content = choices[0].get("message", {}).get("content") if choices else None
        if not isinstance(content, str):
            raise RuntimeError("OpenAICompatBackend response missing choices[0].message.content")
        return content.strip()


@dataclass
class AnthropicBackend:
    """Zero-dependency Anthropic Messages API backend."""

    model: str
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.2
    max_tokens: int = 700
    timeout_s: float = 45.0

    def __post_init__(self) -> None:
        self.base_url = (self.base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        if not self.api_key:
            self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise ValueError("AnthropicBackend requires api_key or ANTHROPIC_API_KEY")

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    def generate(self, prompt: str, system_prompt: str, case: dict[str, Any], trial: int) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt.strip():
            payload["system"] = system_prompt

        body = _post_json(
            f"{self.base_url}/v1/messages",
            payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            timeout_s=self.timeout_s,
        )
        blocks = body.get("content") or []
        parts = [b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)]
        if not parts:
            raise RuntimeError("AnthropicBackend response missing text content blocks")
        return "\n".join(parts).strip()


@dataclass
class CommandBackend:
    """Runs any external agent CLI/script, passing JSON on stdin and reading answer on stdout."""

    command: str
    timeout_s: float = 60.0

    @property
    def name(self) -> str:
        return f"cmd:{self.command}"

    def generate(self, prompt: str, system_prompt: str, case: dict[str, Any], trial: int) -> str:
        payload = json.dumps({
            "case_id": case["id"],
            "prompt": prompt,
            "system_prompt": system_prompt,
            "trial": trial,
        })
        proc = subprocess.run(
            self.command,
            input=payload,
            text=True,
            shell=True,
            capture_output=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CommandBackend exited with {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}")
        out = proc.stdout.strip()
        if out.startswith("{"):
            try:
                parsed = json.loads(out)
                if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
                    return parsed["answer"].strip()
            except json.JSONDecodeError:
                pass
        return out
