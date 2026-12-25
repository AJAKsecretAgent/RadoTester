"""Running one function over many items, in chunks and on several processes.

The Monte Carlo runs of this package are many independent trials: each trial
is one item, and a function of the items of a chunk returns their results.
The chunks are handed to worker processes and their results come back in the
order of the items.
"""

import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import TypeVar

SharedT = TypeVar("SharedT")
ItemT = TypeVar("ItemT")
ResultT = TypeVar("ResultT")

# With this many workers the chunks run in the calling process.
IN_PROCESS_WORKER_COUNT = 1
# How the worker processes are started, the same on every platform. Left to
# the platform it would be "spawn" on macOS and Windows but "fork" on Linux
# with Python 3.11 to 3.13. Every result of this project was computed and
# tested with "spawn"; a forked worker is a copy of a process that may hold
# the threads of the numeric libraries and an OpenGL context, and such a copy
# is not safe to compute in.
START_METHOD = "spawn"


@dataclass(frozen=True)
class RunSettings:
    """How a batch of trials is spread over processes.

    Neither value changes a result.

    Attributes
    ----------
    worker_count
        Number of worker processes; with one, the batch runs in the calling
        process.
    chunk_size
        Number of trials handed to a worker at a time.

    Raises
    ------
    ValueError
        If either value is less than one.
    """

    worker_count: int
    chunk_size: int

    def __post_init__(self) -> None:
        """Check that both counts are positive."""
        if min(self.worker_count, self.chunk_size) < 1:
            raise ValueError(
                "worker_count and chunk_size must be at least one, got "
                f"{self.worker_count} and {self.chunk_size}"
            )


def map_chunks(
    function: Callable[[SharedT, Sequence[ItemT]], ResultT],
    shared: SharedT,
    items: Sequence[ItemT],
    settings: RunSettings,
) -> list[ResultT]:
    """Return ``function(shared, chunk)`` for every chunk of ``items``, in order.

    The items are cut, in their order, into chunks of ``settings.chunk_size``,
    the last one possibly shorter, and the result of each chunk is returned in
    the order of the chunks. A function that treats every item on its own, and
    returns the results of a chunk in the order of its items, therefore gives
    the same results, joined over the chunks, for any number of workers and
    any chunk size.

    Parameters
    ----------
    function
        Called once per chunk with ``shared`` and the items of the chunk. With
        more than one worker it runs in other processes, so it must be a
        function defined at the top level of an importable module, and it,
        ``shared``, the items and its results must be picklable. The other
        processes are started afresh (``START_METHOD``) on every platform.
    shared
        What every call needs besides its items, the simulator for instance;
        it is passed to every worker as an argument.
    items
        One item per trial.
    settings
        Number of worker processes and of items per chunk. With one worker
        the chunks run in the calling process and nothing is pickled.

    Returns
    -------
    One result per chunk; an empty list when there are no items.
    """
    step = settings.chunk_size
    chunks = [items[start : start + step] for start in range(0, len(items), step)]
    call = partial(function, shared)
    if settings.worker_count == IN_PROCESS_WORKER_COUNT:
        return [call(chunk) for chunk in chunks]
    with ProcessPoolExecutor(
        max_workers=settings.worker_count,
        mp_context=multiprocessing.get_context(START_METHOD),
    ) as pool:
        return list(pool.map(call, chunks))
