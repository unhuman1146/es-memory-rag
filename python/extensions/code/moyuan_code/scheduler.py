"""Select source and contracts for a task and enforce required dependencies."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable

from .index import Detail, Snapshot


class MissingBlock(RuntimeError):
    pass


class ContextCapacity(RuntimeError):
    def __init__(self, required: int, available: int):
        super().__init__(f"Required input is {required} tokens; budget is {available}")
        self.required = required
        self.available = available


@dataclass(frozen=True)
class Task:
    task_id: str
    goal: str
    focus: tuple[str, ...]
    constraints: tuple[str, ...] = ()
    progress: tuple[str, ...] = ()
    failing_test: str | None = None
    source_symbols: tuple[str, ...] = ()
    source_paths: tuple[str, ...] = ()
    prefetch_paths: tuple[str, ...] = ()


def choose_pages(
    snapshot: Snapshot, task: Task, *,
    cost: Callable[[dict[str, Detail], tuple[str, ...]], int], limit: int,
    resident: tuple[str, ...] = (),
) -> tuple[dict[str, Detail], tuple[str, ...], tuple[str, ...], list[str]]:
    dependencies = defaultdict(set)
    callers = defaultdict(set)
    for edge in snapshot.dependencies:
        dependencies[edge.caller].add(edge.provider)
        callers[edge.provider].add(edge.caller)

    def close(seeds: dict[str, Detail]) -> dict[str, Detail]:
        needed = dict(seeds)
        queue = deque(needed)
        while queue:
            symbol = queue.popleft()
            if symbol not in snapshot.blocks:
                raise MissingBlock(f"required symbol unavailable: {symbol}")
            for target in sorted(dependencies[symbol]):
                if target not in needed:
                    needed[target] = Detail.CONTRACT
                    queue.append(target)
                elif needed[target] < Detail.CONTRACT:
                    needed[target] = Detail.CONTRACT
        return needed

    roots = dict.fromkeys(task.focus, Detail.SOURCE)
    if task.failing_test:
        roots[task.failing_test] = Detail.SOURCE
        # The test-to-caller edge is supplied by the host. The test and its
        # direct dependencies must be inspectable at their current revisions.
        roots.update(dict.fromkeys(dependencies[task.failing_test], Detail.SOURCE))
    pages = close(roots)
    paths = ()
    required = cost(pages, paths)
    if required > limit:
        raise ContextCapacity(required, limit)

    # Keep only admitted roots in MRU order. Dependencies are rebuilt against
    # the authorized, current snapshot and cannot survive withdrawal of access.
    current = [*task.focus, *(f"file/{path}" for path in task.source_paths),
               *task.source_symbols]
    hot = []
    for key in dict.fromkeys([*current, *resident]):
        if key.startswith("file/"):
            path = key.removeprefix("file/")
            if path not in snapshot.files or cost(pages, (*paths, path)) > limit:
                continue
            paths = (*paths, path)
        elif key not in snapshot.blocks:
            continue
        elif pages.get(key) != Detail.SOURCE:
            try:
                trial = close({**pages, key: Detail.SOURCE})
            except MissingBlock:
                continue
            if cost(trial, paths) > limit:
                continue
            pages = trial
        hot.append(key)

    for path in dict.fromkeys(task.prefetch_paths):
        if path not in paths and path in snapshot.files and cost(pages, (*paths, path)) <= limit:
            paths = (*paths, path)

    optional = sorted({caller for symbol in task.focus for caller in callers[symbol]} - pages.keys())
    omitted = []
    for caller in optional:
        try:
            trial = close({**pages, caller: Detail.CONTRACT})
        except MissingBlock:
            omitted.append(caller)
            continue
        if cost(trial, paths) <= limit:
            pages = trial
        else:
            omitted.append(caller)
    return pages, paths, tuple(omitted), hot


def page_diff(previous: dict, current: dict) -> dict:
    shared = previous.keys() & current.keys()
    return {
        "page_in": sorted(current.keys() - previous.keys()),
        "page_out": sorted(previous.keys() - current.keys()),
        "detail_changes": [
            {"id": key, "from": previous[key]["level"], "to": current[key]["level"]}
            for key in sorted(shared) if previous[key]["level"] != current[key]["level"]
        ],
        "source_changes": [
            {"id": key, "from": previous[key]["sha256"], "to": current[key]["sha256"]}
            for key in sorted(shared) if previous[key]["sha256"] != current[key]["sha256"]
        ],
    }
