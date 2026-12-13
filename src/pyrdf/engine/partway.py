"""Results looked at while the loop fills them: ``OnPartialResult`` and ``OnPartialResultSlot``.

The loop fills a batch of entries at a time and adds the batches up, so what there is of a
result between two batches is what ROOT has of it between two entries. A loop with callbacks
cuts its batches where one of them is due, and calls it then with what has been added up.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

from . import hooks as _hooks

__all__ = ["Callback", "Watch", "on_partial_result"]

#: The slot the results are filled in: a loop that is watched runs here, one task after another.
SLOT = 0

Task = tuple[int, int, int]


class Callback:
    """One function to call with a result so far, every so many entries - or, for 0, once."""

    def __init__(self, action: Any, every: int, call: Callable[[int, Any], Any]) -> None:
        self.action = action
        self.every = every
        self.call = call
        #: The entries the loop has read since it was last called.
        self.seen = 0


class Watch:
    """The callbacks of one loop, and how far each is from its next call."""

    def __init__(self, callbacks: Sequence[Callback], actions: Sequence[Any]) -> None:
        self.once = [each for each in callbacks if not each.every]
        self.repeated = [each for each in callbacks if each.every]
        self.places = {id(action): at for at, action in enumerate(actions)}

    def first(self, nothing: Callable[[Any], Any]) -> None:
        """Call, before any entry is read, those that are called only then, each with its
        result of no entries: what ``nothing`` gives for its action."""
        waiting, self.once = self.once, []
        for each in waiting:
            each.call(SLOT, each.action.so_far(nothing(each.action)))

    def pieces(self, task: Task) -> Iterator[Task]:
        """The task cut at every entry after which a callback is due."""
        start, stop, index = task
        while True:
            end = min([stop, *(start + each.every - each.seen for each in self.repeated)])
            yield start, end, index
            start = end
            if start >= stop:
                return

    def passed(self, piece: Task, accs: Sequence[Any]) -> None:
        """A piece has been read and added up: call those now due, in the order registered."""
        for each in self.repeated:
            each.seen += piece[1] - piece[0]
            if each.seen >= each.every:
                each.seen = 0
                each.call(SLOT, each.action.so_far(accs[self.places[id(each.action)]]))


def on_partial_result(result: Any, every: int, call: Callable[[int, Any], Any]) -> None:
    """Have the loop that fills ``result`` call ``call(slot, so_far)`` every ``every`` entries
    it reads - whether they reach the result or not - or once before it starts, for 0."""
    if every < 0:
        raise ValueError("a partial result is asked for every so many entries, or 0 for once")
    if result.IsReady():
        raise RuntimeError("this result's event loop has run already, so none of it is partial")
    if not result._action.watched:
        raise _hooks.unsupported_error(
            f"{result._action.kind} does not support callbacks: there is nothing of its result "
            f"to look at before the event loop ends"
        )
    result._graph.callbacks.append(Callback(result._action, every, call))
