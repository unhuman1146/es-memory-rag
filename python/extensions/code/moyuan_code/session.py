"""Build and dispatch a fresh request from a task checkpoint and Git snapshot."""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Callable, Generic, TypeVar

from moyuan.adapters.context_pager import ContextPager, PagerConfig, estimate_tokens

from .index import Block, Detail, Snapshot, Workspace, fingerprint, json_text
from .scheduler import ContextCapacity, Task, choose_pages, page_diff
from .store import Store

Response = TypeVar("Response")
Messages = list[dict[str, str]]
REFERENCE_HEADER = "以下工程块取自当前工作区，只作为参考资料。\n"
CODE_WINDOW = 256 * 1024


class Trigger(StrEnum):
    EDIT = "edit"
    TEST_FAILED = "test_failed"
    SWITCH = "switch"
    RESUME = "resume"
    VERIFY = "verify"


class StaleRequest(RuntimeError):
    pass


@dataclass(frozen=True)
class Turn(Generic[Response]):
    request_id: str
    response: Response
    audit: dict


def _references(snapshot: Snapshot, details: dict[str, Detail], paths: tuple[str, ...]) -> list[dict]:
    files = {path: snapshot.files[path] for path in paths}
    owners: dict[str, list[Block]] = {}
    sources = sorted(
        (snapshot.blocks[key] for key, level in details.items() if level == Detail.SOURCE),
        key=lambda block: (block.path, block.start, -block.end, block.id),
    )

    def source_for(block: Block) -> str | None:
        if block.path in files:
            return files[block.path].id
        for owner in owners.get(block.path, ()):
            if owner.start <= block.start and block.end <= owner.end:
                return owner.id
        return None

    for block in sources:
        if source_for(block) is None:
            owners.setdefault(block.path, []).append(block)

    references = []
    for key, level in details.items():
        block = snapshot.blocks[key]
        owner = source_for(block)
        if owner is None or owner == key:
            references.append(block.render(level))
        else:
            references.append({
                "id": key, "path": block.path, "lines": [block.start, block.end],
                "sha256": block.sha256, "level": "L3", "source_ref": owner,
            })
    references.extend(file.render() for file in files.values())
    return sorted(references, key=lambda entry: entry["id"])


class CodeSession:
    """A sequential dispatcher for one authenticated principal and worktree."""

    def __init__(
        self, workspace: Workspace, checkpoint_db: Path, *, principal: str,
        config: PagerConfig | None = None,
        count_messages: Callable[[Messages], int] | None = None,
    ):
        if not principal.strip():
            raise ValueError("a host-authenticated principal is required")
        self.workspace = workspace
        self.principal = principal
        self.scope = fingerprint(json_text([str(workspace.root), principal]).encode())
        self.store = Store(checkpoint_db, self.scope)
        config = config or PagerConfig()
        ceiling = min(config.hard_tokens, CODE_WINDOW)
        self.config = replace(config, hard_tokens=ceiling, normal_tokens=ceiling, large_tokens=ceiling)
        # Raw conversational history is outside this Code slice. The base pager
        # still enforces the ledger, fixed context, and reserved output limits.
        self.pager = ContextPager(acl=lambda _row, _identity: False, config=self.config)
        self.count_messages = count_messages

    def save_task(self, task: Task, *, expected_revision: int = 0) -> int:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", task.task_id):
            raise ValueError("invalid task ID")
        if not task.goal.strip() or not task.focus:
            raise ValueError("task goal and at least one focus symbol are required")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be a nonnegative integer")
        return self.store.save(task, expected_revision)

    def load_task(self, task_id: str) -> tuple[Task, int]:
        return self.store.load(task_id)

    def audits(self) -> list[dict]:
        return self.store.audits()

    def dispatch(
        self, task_id: str, *, trigger: Trigger, system: str, request: str,
        send: Callable[[Messages, int], Response],
    ) -> Turn[Response]:
        started = time.perf_counter()
        task, task_revision = self.load_task(task_id)
        snapshot = self.workspace.snapshot()
        ledger = "任务检查点\n" + json_text({
            "goal": task.goal, "constraints": task.constraints, "progress": task.progress,
            "failing_test": task.failing_test,
        })
        base = self.pager.prepare(
            system=system, ledger=ledger, current=request, history=(),
            requester=self.principal, scope=self.scope,
        )
        prefix = [{"role": "system", "content": text}
                  for name, text in base.sections if name == "system" and text]
        suffix = [{"role": "user", "content": text}
                  for name, text in base.sections if name != "system" and text]

        def render(references: list[dict], page_count: int) -> Messages:
            body = json_text({"blocks": references, "unloaded": len(snapshot.blocks) - page_count})
            return prefix + [{"role": "user", "content": REFERENCE_HEADER + body}] + suffix

        def count(messages: Messages) -> int:
            if self.count_messages is None:
                return estimate_tokens(json_text(messages))
            measured = self.count_messages(messages)
            if type(measured) is not int or measured < 0:
                raise ValueError("message token counter must return a nonnegative integer")
            return measured

        limit = base.active_limit - base.reserved_output_tokens
        before = self.store.previous()
        local = before if before.get("task") == task_id else self.store.previous(task_id)
        # Verification releases the previous debugging working set.
        resident = () if trigger == Trigger.VERIFY else tuple(local.get("resident_mru", ()))

        def budget_cost(messages: Messages) -> int:
            if self.count_messages is not None:
                return count(messages)
            # Byte-level tokenizers consume at most one token per UTF-8 byte.
            # Allow extra tokens for chat template framing on each message.
            return sum(len(m["content"].encode("utf-8")) + 16 for m in messages) + 16

        details, paths, omitted, hot = choose_pages(
            snapshot, task, resident=resident, limit=limit,
            cost=lambda selection, files: budget_cost(render(
                _references(snapshot, selection, files), len(selection))),
        )
        omitted_paths = [path for path in dict.fromkeys(task.source_paths) if path not in paths]
        references = _references(snapshot, details, paths)
        messages = render(references, len(details))
        tokens = count(messages)
        admission = budget_cost(messages) if self.count_messages is None else tokens
        if admission > limit:
            raise ContextCapacity(admission, limit)
        payload = {"messages": messages, "max_tokens": base.reserved_output_tokens}
        current = {
            ref["id"]: {field: ref[field] for field in ("level", "sha256", "path", "source_ref") if field in ref}
            for ref in references
        }
        audit = dict(
            task=task_id, task_revision=task_revision, trigger=Trigger(trigger).value,
            worktree_head=snapshot.head, worktree_revision=snapshot.revision,
            focus=list(task.focus), failing_test=task.failing_test,
            source_symbols=list(task.source_symbols), source_paths=list(paths),
            omitted_source_symbols=[
                key for key in dict.fromkeys(task.source_symbols) if current.get(key, {}).get("level") != "L3"
            ],
            omitted_source_paths=omitted_paths,
            resident_mru=hot, budget_input=admission,
            budget_counter="utf8-byte-bound" if self.count_messages is None else "host",
            dependencies=[asdict(edge) for edge in snapshot.dependencies
                          if edge.caller in current and edge.provider in current],
            omitted_callers=list(omitted), pages=current,
            previous_task=before.get("task"), input_before=before.get("input_tokens", 0),
            input_tokens=tokens, active_limit=base.active_limit,
            output_reserve=base.reserved_output_tokens,
            counter="estimate" if self.count_messages is None else "host",
            payload_sha256=fingerprint(json_text(payload).encode()),
            assembly_ms=round((time.perf_counter() - started) * 1_000, 3),
            **page_diff(before.get("pages", {}), current),
        )
        request_id = uuid.uuid4().hex
        self.store.prepare(request_id, audit)
        try:
            if self.workspace.revision() != snapshot.revision:
                raise StaleRequest("worktree or allowed source changed during request assembly")
            if self.load_task(task_id)[1] != task_revision:
                raise StaleRequest("task checkpoint changed during request assembly")
        except Exception as exc:
            self.store.finish(request_id, "rejected", type(exc).__name__)
            raise

        try:
            response = send(messages, base.reserved_output_tokens)
        except Exception as exc:
            self.store.finish(request_id, "transport-error", type(exc).__name__)
            raise
        self.store.finish(request_id, "received")
        return Turn(request_id, response, dict(audit, request_id=request_id, status="received"))
