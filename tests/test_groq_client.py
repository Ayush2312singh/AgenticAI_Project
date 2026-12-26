import httpx2
import pytest

from backend.llm.groq_client import API_URL, DEFAULT_MODEL, GroqClient, LLMError

KEY = "gsk_test_key_1234567890abcdef"


def make_client(handler, **options):
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return GroqClient(api_key=options.pop("api_key", KEY), http=http, **options)


def ok_response(text="Hello [1]"):
    return httpx2.Response(
        200, json={"model": "openai/gpt-oss-120b", "choices": [{"message": {"content": text}}],
                   "usage": {"prompt_tokens": 50, "completion_tokens": 7}},
    )


def test_request_has_the_right_shape():
    seen = {}

    def handler(request):
        seen["url"], seen["auth"] = str(request.url), request.headers["authorization"]
        seen["body"] = __import__("json").loads(request.content)
        return ok_response()

    result = make_client(handler).complete("be brief", "question?", max_tokens=300)
    body = seen["body"]
    assert seen["url"] == API_URL and seen["auth"] == f"Bearer {KEY}"
    assert body["model"] == DEFAULT_MODEL
    assert body["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "question?"}]
    assert body["max_completion_tokens"] == 300 and body["temperature"] <= 0.2
    assert body["reasoning_effort"] == "low" and body["include_reasoning"] is False
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("Hello [1]", 50, 7)


def test_reasoning_options_are_only_sent_to_models_that_support_them():
    bodies = []

    def handler(request):
        bodies.append(__import__("json").loads(request.content))
        return ok_response()

    make_client(handler, model="llama-3.3-70b-versatile").complete("s", "u")
    assert "reasoning_effort" not in bodies[0] and "include_reasoning" not in bodies[0]


def test_model_and_key_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_env_0123456789")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    seen = {}

    def handler(request):
        seen["auth"], seen["model"] = request.headers["authorization"], __import__("json").loads(request.content)["model"]
        return ok_response()

    GroqClient(http=httpx2.Client(transport=httpx2.MockTransport(handler))).complete("s", "u")
    assert seen == {"auth": "Bearer gsk_from_env_0123456789", "model": "openai/gpt-oss-20b"}


def test_missing_key_is_explained_and_nothing_is_sent(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    called = []
    client = make_client(lambda request: called.append(1) or ok_response(), api_key="")
    with pytest.raises(LLMError, match=".env") as error:
        client.complete("s", "u")
    assert error.value.status_code == 503 and called == []


def test_rejected_key():
    with pytest.raises(LLMError, match="rejected") as error:
        make_client(lambda request: httpx2.Response(401, json={"error": {"message": "Invalid API Key"}})).complete("s", "u")
    assert error.value.status_code == 503 and KEY not in str(error.value)


def test_rate_limit_with_and_without_retry_after():
    with pytest.raises(LLMError, match="7 seconds") as error:
        make_client(lambda request: httpx2.Response(429, headers={"retry-after": "7"}, json={})).complete("s", "u")
    assert (error.value.status_code, error.value.retry_after) == (429, 7)
    with pytest.raises(LLMError, match="a minute") as error:
        make_client(lambda request: httpx2.Response(429, json={})).complete("s", "u")
    assert error.value.retry_after is None


def test_the_key_never_appears_in_error_messages():
    leaky = httpx2.Response(500, json={"error": {"message": f"boom while using {KEY}"}})
    with pytest.raises(LLMError) as error:
        make_client(lambda request: leaky).complete("s", "u")
    assert KEY not in str(error.value) and error.value.status_code == 502


def test_non_json_error_body_is_handled():
    with pytest.raises(LLMError) as error:
        make_client(lambda request: httpx2.Response(503, text="<html>down</html>")).complete("s", "u")
    assert error.value.status_code == 502


def test_network_problems():
    def slow(request):
        raise httpx2.TimeoutException("slow", request=request)

    def down(request):
        raise httpx2.ConnectError("down", request=request)

    with pytest.raises(LLMError) as timeout:
        make_client(slow).complete("s", "u")
    with pytest.raises(LLMError) as offline:
        make_client(down).complete("s", "u")
    assert (timeout.value.status_code, offline.value.status_code) == (504, 502)


@pytest.mark.parametrize("body", [{"choices": []}, {"choices": [{"message": {"content": "  "}}]}, {"choices": [{"message": {"content": None}}]}, {}])
def test_empty_answers_are_reported(body):
    with pytest.raises(LLMError, match="no answer") as error:
        make_client(lambda request: httpx2.Response(200, json=body)).complete("s", "u")
    assert error.value.status_code == 502
