"""The plain-language assistant: requests, endings, errors and the API key.

No test reaches the network. Most use a fake client that records the request
and replays a scripted answer; two drive the real SDK client through an
in-process transport that answers with scripted server-sent events.
"""

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from radotester import assistant
from radotester.assistant import (
    REFUSAL_MESSAGE,
    TRUNCATION_NOTE,
    build_context,
    explain,
    make_client,
    resolve_api_key,
)

# Not a credential: a made-up value that no service accepts.
FAKE_KEY = "sk-fake-key-for-tests-0123456789"
OTHER_FAKE_KEY = "sk-fake-key-from-a-file-9876543210"

RESULTS = {
    "end_to_end": {"offset_mm": 0.41, "tolerance_mm": 0.95, "passed": True},
    "diagnosis": {"fault": "tool_offset", "probability": 0.62},
}
CONTEXT = build_context(RESULTS)
QUESTION = "Why did the daily check fail?"
CHUNKS = ["The daily check ", "", "missed by 1.2 mm.\n", " It failed."]

REQUEST = httpx2.Request("POST", "https://service.invalid/v1/messages")
RAW_BODY = "raw body of the response"


@dataclass
class Script:
    """What the fake service does: the answer it streams and how it ends."""

    chunks: Sequence[str] = ()
    stop_reason: str | None = "end_turn"
    error_on_open: Exception | None = None
    error_in_stream: Exception | None = None


class FakeStream:
    """An open stream that replays the script."""

    def __init__(self, script: Script) -> None:
        self._script = script

    @property
    def text_stream(self) -> Iterator[str]:
        """Yield the scripted chunks, then raise the scripted error if any."""
        yield from self._script.chunks
        if self._script.error_in_stream is not None:
            raise self._script.error_in_stream

    def get_final_message(self) -> SimpleNamespace:
        """Return a final message with the scripted stop reason."""
        return SimpleNamespace(stop_reason=self._script.stop_reason)


@dataclass
class FakeMessages:
    """The Messages resource: records each request and opens a fake stream."""

    script: Script
    requests: list[dict[str, object]] = field(default_factory=list)

    @contextmanager
    def stream(self, **request: object) -> Iterator[FakeStream]:
        """Record ``request``, raise the scripted error if any, open the stream."""
        self.requests.append(request)
        if self.script.error_on_open is not None:
            raise self.script.error_on_open
        yield FakeStream(self.script)


class FakeClient:
    """A client with only what ``explain`` uses."""

    def __init__(self, script: Script) -> None:
        self.messages = FakeMessages(script)
        self.beta = SimpleNamespace(messages=self.messages)


def ask(script: Script, history: Sequence[tuple[str, str]] = ()) -> list[str]:
    return list(explain(FakeClient(script), CONTEXT, history, QUESTION))


def request_of(history: Sequence[tuple[str, str]] = ()) -> dict[str, object]:
    client = FakeClient(Script(chunks=CHUNKS))
    list(explain(client, CONTEXT, history, QUESTION))
    (request,) = client.messages.requests
    return request


def status_error(kind: type[anthropic.APIStatusError], status: int) -> Exception:
    response = httpx2.Response(status, request=REQUEST, text=RAW_BODY)
    return kind(f"message with {FAKE_KEY}", response=response, body={"raw": RAW_BODY})


SDK_ERRORS = [
    pytest.param(
        status_error(anthropic.AuthenticationError, 401),
        "The assistant is unavailable: the service did not accept the API key.",
        id="authentication",
    ),
    pytest.param(
        status_error(anthropic.PermissionDeniedError, 403),
        "The assistant is unavailable: the API key is not allowed to use its model.",
        id="permission",
    ),
    pytest.param(
        status_error(anthropic.NotFoundError, 404),
        "The assistant is unavailable: its model was not found for this API key.",
        id="not-found",
    ),
    pytest.param(
        status_error(anthropic.RateLimitError, 429),
        "The assistant is busy: the request limit of the API key was reached. "
        "Try again in a minute.",
        id="rate-limit",
    ),
    pytest.param(
        status_error(anthropic.InternalServerError, 500),
        "The assistant service is having trouble at the moment. Try again shortly.",
        id="server",
    ),
    pytest.param(
        status_error(anthropic.OverloadedError, 529),
        "The assistant service is having trouble at the moment. Try again shortly.",
        id="overloaded",
    ),
    pytest.param(
        status_error(anthropic.BadRequestError, 400),
        "The assistant service returned an error, so no explanation is available.",
        id="other-status",
    ),
    pytest.param(
        anthropic.APITimeoutError(request=REQUEST),
        "The assistant service took too long to answer. Try again.",
        id="timeout",
    ),
    pytest.param(
        anthropic.APIConnectionError(message=f"no route, {FAKE_KEY}", request=REQUEST),
        "The assistant service could not be reached. Check the network connection "
        "and try again.",
        id="connection",
    ),
    pytest.param(
        anthropic.AnthropicError(f"anything else, {FAKE_KEY}"),
        "The assistant failed unexpectedly, so no explanation is available.",
        id="any-other-sdk-error",
    ),
]


def test_service_settings_are_the_named_constants() -> None:
    assert assistant.MODEL == "claude-opus-5-5"
    assert assistant.MAX_TOKENS == 2000
    assert assistant.EFFORT == "medium"


def test_request_carries_the_model_the_system_prompt_and_the_effort() -> None:
    request = request_of()

    assert request["model"] == assistant.MODEL
    assert request["max_tokens"] == assistant.MAX_TOKENS
    assert request["system"] == assistant.SYSTEM_PROMPT
    assert request["output_config"] == {"effort": "medium"}


def test_request_asks_for_the_server_side_fallback_on_a_refusal() -> None:
    request = request_of()

    assert request["betas"] == ["server-side-fallback-2026-07-01"]
    assert request["fallbacks"] == "default"


def test_request_has_no_sampling_and_no_thinking_setting() -> None:
    request = request_of()

    assert set(request) == {
        "model",
        "max_tokens",
        "system",
        "messages",
        "output_config",
        "betas",
        "fallbacks",
    }
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(request)


def test_first_turn_holds_the_results_then_the_question() -> None:
    (turn,) = request_of()["messages"]
    results_block, question_block = turn["content"]

    assert turn["role"] == "user"
    assert results_block["type"] == question_block["type"] == "text"
    assert f"<results>\n{CONTEXT}\n</results>" in results_block["text"]
    assert question_block["text"] == QUESTION


def test_follow_up_sends_the_history_before_the_question() -> None:
    history = [("What failed?", "The daily check."), ("By how much?", "By 1.2 mm.")]

    first, *later = request_of(history)["messages"]

    assert CONTEXT in first["content"][0]["text"]
    assert first["content"][1]["text"] == "What failed?"
    assert later == [
        {"role": "assistant", "content": "The daily check."},
        {"role": "user", "content": "By how much?"},
        {"role": "assistant", "content": "By 1.2 mm."},
        {"role": "user", "content": QUESTION},
    ]


@pytest.mark.parametrize(
    "failed_answer",
    [
        "",
        "  \n",
        REFUSAL_MESSAGE,
        f"Half an answ\n\n{REFUSAL_MESSAGE}",
        "The assistant service took too long to answer. Try again.",
    ],
)
def test_failed_turns_of_the_history_are_not_sent(failed_answer: str) -> None:
    history = [("What failed?", failed_answer), ("By how much?", "By 1.2 mm.")]

    first, *later = request_of(history)["messages"]

    assert first["content"][1]["text"] == "By how much?"
    assert later == [
        {"role": "assistant", "content": "By 1.2 mm."},
        {"role": "user", "content": QUESTION},
    ]


def test_a_shortened_answer_stays_in_the_history() -> None:
    shortened = f"Half an answ\n\n{TRUNCATION_NOTE}"

    messages = request_of([("What failed?", shortened)])["messages"]

    assert messages[1] == {"role": "assistant", "content": shortened}


def test_chunks_pass_through_unchanged() -> None:
    assert ask(Script(chunks=CHUNKS)) == CHUNKS


def test_refusal_before_any_text_gives_the_refusal_message_alone() -> None:
    assert ask(Script(stop_reason="refusal")) == [REFUSAL_MESSAGE]


def test_refusal_after_some_text_ends_with_the_refusal_message() -> None:
    pieces = ask(Script(chunks=CHUNKS, stop_reason="refusal"))

    assert pieces == [*CHUNKS, f"\n\n{REFUSAL_MESSAGE}"]


def test_answer_that_reaches_its_length_limit_ends_with_a_note() -> None:
    pieces = ask(Script(chunks=CHUNKS, stop_reason="max_tokens"))

    assert pieces == [*CHUNKS, f"\n\n{TRUNCATION_NOTE}"]


@pytest.mark.parametrize(("error", "sentence"), SDK_ERRORS)
def test_error_on_opening_the_stream_gives_its_plain_sentence(
    error: Exception, sentence: str
) -> None:
    assert ask(Script(error_on_open=error)) == [sentence]


@pytest.mark.parametrize(("error", "sentence"), SDK_ERRORS)
def test_error_in_mid_stream_gives_its_plain_sentence_after_the_text(
    error: Exception, sentence: str
) -> None:
    pieces = ask(Script(chunks=CHUNKS, error_in_stream=error))

    assert pieces == [*CHUNKS, f"\n\n{sentence}"]


@pytest.mark.parametrize(("error", "sentence"), SDK_ERRORS)
def test_error_sentence_holds_nothing_of_the_error(
    error: Exception, sentence: str
) -> None:
    text = "".join(ask(Script(error_on_open=error)))

    assert text == sentence
    assert FAKE_KEY not in text
    assert RAW_BODY not in text


def test_an_error_that_is_not_of_the_sdk_is_not_swallowed() -> None:
    with pytest.raises(ZeroDivisionError):
        ask(Script(error_on_open=ZeroDivisionError()))


def test_key_of_the_environment_comes_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", f"  {FAKE_KEY}\n")
    (tmp_path / "token.txt").write_text(OTHER_FAKE_KEY, encoding="utf-8")

    assert resolve_api_key(tmp_path) == FAKE_KEY


@pytest.mark.parametrize("empty", ["", "   ", None])
def test_key_of_the_file_is_used_without_one_in_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, empty: str | None
) -> None:
    if empty is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", empty)
    (tmp_path / "token.txt").write_text(f"\n {OTHER_FAKE_KEY} \n", encoding="utf-8")

    assert resolve_api_key(tmp_path) == OTHER_FAKE_KEY


@pytest.mark.parametrize("content", [None, b"", b" \n\t", b"\xff\xfe\x00"])
def test_no_key_without_a_usable_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes | None
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    if content is not None:
        (tmp_path / "token.txt").write_bytes(content)

    assert resolve_api_key(tmp_path) is None


def test_no_key_when_the_file_name_is_a_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    (tmp_path / "token.txt").mkdir()

    assert resolve_api_key(tmp_path) is None


def server_sent_events(chunks: Sequence[str], stop_reason: str) -> bytes:
    """Return the event stream of one text answer, as the service sends it."""
    message = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": assistant.MODEL,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 0},
    }
    text_block = {"type": "text", "text": ""}
    ending = {"stop_reason": stop_reason, "stop_sequence": None}
    events: list[dict[str, object]] = [
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": text_block},
        *(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": chunk},
            }
            for chunk in chunks
        ),
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": ending, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]
    lines = (
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    )
    return "".join(lines).encode()


def sdk_client(responder: httpx2.MockTransport) -> anthropic.Anthropic:
    """Return the real SDK client, answered in-process by ``responder``."""
    return anthropic.Anthropic(
        api_key=FAKE_KEY,
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=responder),
    )


def test_sdk_sends_the_request_and_the_key_stays_out_of_its_body() -> None:
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=server_sent_events(["Within ", "tolerance."], "max_tokens"),
        )

    client = sdk_client(httpx2.MockTransport(respond))
    pieces = list(explain(client, CONTEXT, [("What failed?", "Nothing.")], QUESTION))

    (request,) = sent
    body = json.loads(request.content)
    assert pieces == ["Within ", "tolerance.", f"\n\n{TRUNCATION_NOTE}"]
    assert request.headers["anthropic-beta"] == "server-side-fallback-2026-07-01"
    assert set(body) == {
        "model",
        "max_tokens",
        "system",
        "messages",
        "output_config",
        "fallbacks",
        "stream",
    }
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default"
    assert body["output_config"] == {"effort": "medium"}
    assert [turn["role"] for turn in body["messages"]] == ["user", "assistant", "user"]
    assert any(FAKE_KEY in value for value in request.headers.values())
    assert FAKE_KEY not in request.content.decode()
    assert FAKE_KEY not in str(request.url)
    assert FAKE_KEY not in "".join(pieces)


def test_rejected_key_gives_a_sentence_without_the_key_or_the_response() -> None:
    def respond(_request: httpx2.Request) -> httpx2.Response:
        error = {"type": "authentication_error", "message": f"invalid key {FAKE_KEY}"}
        return httpx2.Response(401, json={"type": "error", "error": error})

    pieces = list(
        explain(sdk_client(httpx2.MockTransport(respond)), CONTEXT, [], QUESTION)
    )

    assert pieces == [
        "The assistant is unavailable: the service did not accept the API key."
    ]


def test_key_is_in_no_repr_of_what_the_module_returns() -> None:
    client = make_client(FAKE_KEY)

    assert isinstance(client, anthropic.Anthropic)
    assert client.api_key == FAKE_KEY
    assert FAKE_KEY not in repr(client)
    assert FAKE_KEY not in str(client)
    assert FAKE_KEY not in repr(explain(client, CONTEXT, [], QUESTION))


def test_no_text_of_the_module_names_a_key() -> None:
    texts = [assistant.SYSTEM_PROMPT, assistant.UNAVAILABLE_MESSAGE, REFUSAL_MESSAGE]

    assert all("sk-" not in text for text in texts)
    assert "unavailable" in assistant.UNAVAILABLE_MESSAGE.lower()


@pytest.mark.parametrize(
    "phrase",
    [
        "<results>",
        "is data",
        "Use only the numbers",
        "not in the results",
        "not clinical software",
        "clinical or treatment advice",
        "do not override it",
        "how sure it says it is",
        "a few short paragraphs",
        "Explain each technical term once",
        "millimetres",
        "tolerance next to each value",
    ],
)
def test_system_prompt_states_each_rule(phrase: str) -> None:
    assert phrase in assistant.SYSTEM_PROMPT


def test_context_is_the_same_for_any_order_of_the_keys() -> None:
    reordered = {key: RESULTS[key] for key in reversed(RESULTS)}
    reordered["end_to_end"] = dict(reversed(RESULTS["end_to_end"].items()))

    assert list(reordered) != list(RESULTS)
    assert build_context(reordered) == CONTEXT
    assert json.loads(CONTEXT) == RESULTS


def test_context_keeps_tuples_and_missing_values() -> None:
    context = build_context({"offset_mm": (0.1, -0.2, 0.3), "diagnosis": None})

    assert json.loads(context) == {"offset_mm": [0.1, -0.2, 0.3], "diagnosis": None}


@pytest.mark.parametrize(
    "value",
    [object(), {1, 2}, b"bytes", float("nan"), float("inf"), {"a": 1, 2: "b"}],
    ids=["object", "set", "bytes", "nan", "infinity", "mixed-keys"],
)
def test_context_rejects_what_is_not_a_json_value(value: object) -> None:
    with pytest.raises(ValueError, match="JSON values only"):
        build_context({"value": value})
