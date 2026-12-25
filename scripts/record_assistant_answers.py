"""Record the assistant's answers for the stories of the explorer page.

The explorer page is static, so it cannot ask the plain-language assistant
anything. This script asks once, ahead of time: for every story of
``configs/explorer.yaml`` it takes the results document that
``scripts/export_explorer.py`` wrote into ``assistant_documents.json``, which
is the document that the dashboard hands the assistant for that machine, asks
``radotester.assistant.explain`` one fixed question about it, and writes the
answers into ``assistant_answers.json`` beside it.

It sends one request per story to the external service of the assistant and
needs an API key, found as the dashboard finds it; the key is never printed
or written. With ``--dry-run`` it sends nothing and needs no key: it prints
the documents and the question that it would send.

A text is recorded as an answer only when the named model wrote all of it.
A request that fails, an answer that the model declines or that is cut
short, an empty answer and an answer that a substitute model took over are
recorded as failures, with the reason and without an answer.
"""

import argparse
import datetime
import hashlib
import json
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Unpack

from radotester import assistant
from radotester.assistant import (
    AnswerStream,
    AssistantClient,
    AssistantRequest,
    FinalMessage,
    StreamEvent,
    StreamingMessages,
)
from radotester.explorer import canonical_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "docs" / "explorer" / "data"

# The file of results documents that the export writes, and the file of
# answers that this script writes.
DOCUMENTS_FILE = "assistant_documents.json"
ANSWERS_FILE = "assistant_answers.json"

QUESTION = assistant.DEFAULT_QUESTION

# Why a text is not an answer, as the answers file states it.
SERVICE_FAILED = "The request to the assistant service failed."
DECLINED = "The model declined to answer."
CUT_SHORT = "The answer reached its length limit and was cut short."
SUBSTITUTE_ANSWERED = (
    "The service handed the question to a substitute model, so the text is "
    "not an answer of the named model."
)
NO_TEXT = "The model returned no text."
UNEXPECTED = "The assistant failed unexpectedly."

NO_DOCUMENTS_MESSAGE = (
    "No results documents were found. Run 'make explorer-data' first: it "
    f"writes {DOCUMENTS_FILE}, which holds what the assistant is asked about."
)
DRY_RUN_RULE = "=" * 72

Document = dict[str, Any]
ClientFactory = Callable[[str], AssistantClient]


class WatchedStream:
    """An open streamed answer that notes why it would not be an answer."""

    def __init__(self, stream: AnswerStream, reasons: list[str]) -> None:
        self._stream = stream
        self._reasons = reasons

    def __iter__(self) -> Iterator[StreamEvent]:
        """Yield the events unchanged; note where a substitute model takes over."""
        for event in self._stream:
            if (
                event.type == assistant.BLOCK_START_EVENT
                and event.content_block.type == assistant.FALLBACK_BLOCK
            ):
                self._reasons.append(SUBSTITUTE_ANSWERED)
            yield event

    def get_final_message(self) -> FinalMessage:
        """Return the complete message; note an answer declined or cut short."""
        final = self._stream.get_final_message()
        if final.stop_reason == assistant.REFUSAL_STOP_REASON:
            self._reasons.append(DECLINED)
        elif final.stop_reason == assistant.MAX_TOKENS_STOP_REASON:
            self._reasons.append(CUT_SHORT)
        return final


class WatchedMessages:
    """The Messages resource of a client, with every stream watched."""

    def __init__(self, messages: StreamingMessages, reasons: list[str]) -> None:
        self._messages = messages
        self._reasons = reasons

    @contextmanager
    def stream(self, **request: Unpack[AssistantRequest]) -> Iterator[AnswerStream]:
        """Open a watched stream; note an error that ends it, and raise it again."""
        try:
            with self._messages.stream(**request) as stream:
                yield WatchedStream(stream, self._reasons)
        except Exception:
            self._reasons.append(SERVICE_FAILED)
            raise


def watched(client: AssistantClient, reasons: list[str]) -> AssistantClient:
    """Return ``client`` with its answers watched.

    Every reason for which a streamed answer of the returned client is not
    an answer of the named model is appended to ``reasons``: an error of the
    request, a declined answer, an answer cut short, and a substitute model
    taking over, which ``explain`` does not show when it happens before any
    text. The requests and the events are passed on unchanged.
    """
    messages = WatchedMessages(client.beta.messages, reasons)
    watching: AssistantClient = SimpleNamespace(
        beta=SimpleNamespace(messages=messages), close=client.close
    )
    return watching


def ask(client: AssistantClient, context: str) -> tuple[str, list[str]]:
    """Ask the fixed question about ``context`` and return the text and its flaws.

    Returns the text that ``radotester.assistant.explain`` yields and the
    reasons for which it is not an answer of the named model; the text is an
    answer when there is no reason. One request is sent.
    """
    reasons: list[str] = []
    try:
        text = "".join(
            assistant.explain(watched(client, reasons), context, [], QUESTION)
        )
    except Exception:
        return assistant.UNEXPECTED_FAILURE_MESSAGE, [*reasons, UNEXPECTED]
    if not text.strip() or text.strip() == assistant.NO_TEXT_MESSAGE:
        reasons.append(NO_TEXT)
    return text, reasons


def answer_entry(
    story: Mapping[str, Any], client: AssistantClient, recorded_on: str
) -> Document:
    """Ask about the results document of ``story`` and return its entry.

    ``story`` is one entry of the documents file. The entry holds the
    scenario and the title of the story, the question, the model that the
    request names, the date ``recorded_on``, the SHA-256 of the document as
    it was sent, and either the answer or, under ``failure``, the reasons
    for which there is none and the text that was shown instead.

    Raises
    ------
    ValueError
        If the results document cannot be written for the assistant.
    """
    context = assistant.build_context(story["document"])
    text, reasons = ask(client, context)
    return {
        "scenario": story["scenario"],
        "title": story["title"],
        "question": QUESTION,
        "model": assistant.MODEL,
        "recorded_on": recorded_on,
        "document_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
        "answer": None if reasons else text,
        "failure": {"reasons": reasons, "shown": text} if reasons else None,
    }


def record(
    stories: Sequence[Mapping[str, Any]], client: AssistantClient, recorded_on: str
) -> list[Document]:
    """Return the entry of every story of ``stories``, one request each, in order.

    Raises
    ------
    ValueError
        As ``answer_entry``.
    """
    entries = []
    for story in stories:
        entry = answer_entry(story, client, recorded_on)
        outcome = "answer recorded" if entry["failure"] is None else "no answer"
        print(f"{entry['scenario']}: {outcome}", flush=True)
        entries.append(entry)
    return entries


def read_stories(data_dir: Path) -> list[Document]:
    """Return the stories with their results documents, as the export wrote them.

    Raises
    ------
    SystemExit
        If the export has not written the documents file into ``data_dir``.
    """
    path = data_dir / DOCUMENTS_FILE
    if not path.is_file():
        raise SystemExit(NO_DOCUMENTS_MESSAGE)
    stories: list[Document] = json.loads(path.read_text(encoding="utf-8"))
    return stories


def print_dry_run(stories: Sequence[Mapping[str, Any]]) -> None:
    """Print, for every story, the question and the document that would be sent."""
    for story in stories:
        print(DRY_RUN_RULE)
        print(f"scenario: {story['scenario']} ({story['title']})")
        print(f"model: {assistant.MODEL}")
        print(f"question: {QUESTION}")
        print(assistant.build_context(story["document"]))
    print(DRY_RUN_RULE)
    print(f"{len(stories)} request(s) would be sent; nothing was sent.")


def iso_date(text: str) -> str:
    """Return ``text`` when it is a calendar date written as YYYY-MM-DD.

    Raises
    ------
    argparse.ArgumentTypeError
        If ``text`` is not such a date.
    """
    try:
        return datetime.date.fromisoformat(text).isoformat()
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"'{text}' is not a date written as YYYY-MM-DD"
        ) from error


def main(
    arguments: Sequence[str], make_client: ClientFactory = assistant.make_client
) -> None:
    """Record the answers, or print what would be sent with ``--dry-run``.

    ``make_client`` returns the client that sends with an API key; the tests
    pass one that reaches no service.

    Raises
    ------
    SystemExit
        With a plain message when the documents are missing, when there is
        no API key, when no date is given, or when a story got no answer;
        the answers file is written in the last case too.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--date",
        type=iso_date,
        help="the day of the recording, YYYY-MM-DD; it is written beside every answer",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the documents and the question; send nothing and need no key",
    )
    options = parser.parse_args(arguments)
    stories = read_stories(options.data_dir)
    if options.dry_run:
        print_dry_run(stories)
        return
    if options.date is None:
        parser.error("--date YYYY-MM-DD is required to record answers")
    api_key = assistant.resolve_api_key(REPO_ROOT)
    if api_key is None:
        raise SystemExit(assistant.UNAVAILABLE_MESSAGE)
    with closing(make_client(api_key)) as client:
        entries = record(stories, client, options.date)
    path = options.data_dir / ANSWERS_FILE
    path.write_text(canonical_json(entries, None), encoding="utf-8", newline="\n")
    failed = [entry["scenario"] for entry in entries if entry["failure"] is not None]
    print(f"wrote {path.name}: {len(entries) - len(failed)} answer(s) recorded")
    if failed:
        raise SystemExit(
            f"No answer was recorded for: {', '.join(failed)}. The file states "
            "the reason for each; run the command again to try once more."
        )


if __name__ == "__main__":
    main(sys.argv[1:])
