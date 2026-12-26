"""Talk to Groq's chat API (it follows the same format as OpenAI's)."""

import os
from dataclasses import dataclass

import httpx2

API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"


class LLMError(Exception):
    """A problem with the language model, with the HTTP status our API should answer with."""

    def __init__(self, message: str, status_code: int = 502, retry_after: int | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None


class GroqClient:
    def __init__(self, api_key: str | None = None, model: str | None = None, http: httpx2.Client | None = None):
        self._api_key = api_key
        self.model = model or os.environ.get("GROQ_MODEL") or DEFAULT_MODEL
        self._http = http

    def _key(self) -> str:
        key = self._api_key or os.environ.get("GROQ_API_KEY", "")
        if not key.strip():
            raise LLMError("GROQ_API_KEY is not set. Put it in the .env file and restart the server.", 503)
        return key.strip()

    def complete(self, system: str, user: str, *, max_tokens: int = 1200) -> LLMResult:
        key = self._key()
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.1,  # low: we want careful answers, not creative ones
            "max_completion_tokens": max_tokens,
        }
        if self.model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"  # less hidden "thinking", so fewer tokens are used
            payload["include_reasoning"] = False

        def clean(text: str) -> str:  # never let the key appear in a message
            return text.replace(key, "***")[:200]

        http = self._http or httpx2.Client(timeout=60)
        try:
            response = http.post(API_URL, json=payload, headers={"Authorization": f"Bearer {key}"})
        except httpx2.TimeoutException:
            raise LLMError("Groq took too long to answer", 504)
        except httpx2.HTTPError:
            raise LLMError("Could not reach Groq", 502)
        finally:
            if self._http is None:
                http.close()

        if response.status_code != 200:
            try:
                detail = clean(str(response.json().get("error", {}).get("message", "")))
            except ValueError:
                detail = ""
            if response.status_code in (401, 403):
                raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in the .env file.", 503)
            if response.status_code == 429:
                header = response.headers.get("retry-after", "")
                retry_after = int(header) if header.isdigit() else None
                wait = f" Try again in about {retry_after} seconds." if retry_after else " Try again in a minute."
                raise LLMError("Groq's rate limit was reached." + wait, 429, retry_after)
            raise LLMError(f"Groq returned an error ({response.status_code}). {detail}".strip(), 502)

        body = response.json()
        text = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if not text.strip():
            raise LLMError("The model returned no answer (it may have used all its tokens while thinking)", 502)
        usage = body.get("usage") or {}
        return LLMResult(text.strip(), body.get("model", self.model), usage.get("prompt_tokens"), usage.get("completion_tokens"))


_client: GroqClient | None = None


def get_llm() -> GroqClient:
    """One shared client. Tests replace this function with a fake."""
    global _client
    if _client is None:
        _client = GroqClient()
    return _client
