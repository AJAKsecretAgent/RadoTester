"""The chunked runner: one function over many items, on one or several processes.

The function run on other processes is ``numpy.multiply``, which pickles by
its name: called with the shared value and a chunk it returns the chunk times
that value, one number per item and in their order.
"""

import math
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pytest

from radotester.montecarlo import parallel
from radotester.montecarlo.parallel import RunSettings, map_chunks

# Twenty-three items: a prime number, so no chunk size above one divides it
# and the last chunk is shorter than the others.
ITEMS = [float(value) for value in range(23)]
FACTOR = 2.5

IN_PROCESS = RunSettings(worker_count=1, chunk_size=4)


def test_items_are_cut_into_chunks_in_their_order() -> None:
    def chunk_as_given(_shared: str, chunk: Sequence[float]) -> list[float]:
        return list(chunk)

    chunks = map_chunks(chunk_as_given, "shared", ITEMS[:10], IN_PROCESS)

    assert chunks == [
        [0.0, 1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0, 7.0],
        [8.0, 9.0],
    ]


@pytest.mark.parametrize(
    "settings",
    [
        RunSettings(worker_count=1, chunk_size=1),
        RunSettings(worker_count=1, chunk_size=50),
        RunSettings(worker_count=2, chunk_size=23),
        RunSettings(worker_count=3, chunk_size=4),
        RunSettings(worker_count=3, chunk_size=5),
    ],
)
def test_results_are_the_same_for_any_worker_count_and_chunk_size(
    settings: RunSettings,
) -> None:
    reference = np.concatenate(map_chunks(np.multiply, FACTOR, ITEMS, IN_PROCESS))

    chunks = map_chunks(np.multiply, FACTOR, ITEMS, settings)

    assert len(chunks) == math.ceil(len(ITEMS) / settings.chunk_size)
    # Bit for bit, and in the order of the items.
    assert np.concatenate(chunks).tobytes() == reference.tobytes()
    assert np.array_equal(reference, FACTOR * np.array(ITEMS))


@pytest.mark.parametrize("worker_count", [1, 3])
def test_no_items_give_no_results(worker_count: int) -> None:
    settings = RunSettings(worker_count=worker_count, chunk_size=4)

    assert map_chunks(np.multiply, FACTOR, [], settings) == []


def test_one_worker_runs_in_the_calling_process() -> None:
    # A function defined here cannot be pickled, and the shared object reaches
    # it as the very object given, not as a copy: nothing left this process.
    shared = object()
    seen: list[tuple[int, bool]] = []

    def record(given: object, chunk: Sequence[float]) -> int:
        seen.append((os.getpid(), given is shared))
        return len(chunk)

    sizes = map_chunks(record, shared, ITEMS, IN_PROCESS)

    assert sizes == [4, 4, 4, 4, 4, 3]
    assert seen == [(os.getpid(), True)] * 6


def test_the_shared_value_reaches_every_chunk() -> None:
    settings = RunSettings(worker_count=2, chunk_size=6)

    doubled = map_chunks(np.multiply, 2.0, ITEMS, settings)
    tripled = map_chunks(np.multiply, 3.0, ITEMS, settings)

    for chunk, other in zip(doubled, tripled, strict=True):
        assert np.array_equal(1.5 * chunk, other)


def test_workers_are_started_afresh_whatever_the_platform_would_choose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The pool is the real one; it only records how it was asked for.
    asked: list[dict[str, Any]] = []

    class RecordingPool(ProcessPoolExecutor):
        def __init__(self, **settings: Any) -> None:
            asked.append(settings)
            super().__init__(**settings)

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", RecordingPool)

    chunks = map_chunks(np.multiply, FACTOR, ITEMS, RunSettings(2, 6))

    (settings,) = asked
    assert parallel.START_METHOD == "spawn"
    assert settings["mp_context"].get_start_method() == "spawn"
    assert settings["max_workers"] == 2
    assert np.array_equal(np.concatenate(chunks), FACTOR * np.array(ITEMS))
