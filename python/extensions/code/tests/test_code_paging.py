import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from moyuan.adapters.context_pager import PagerConfig

from moyuan_code import (
    CheckpointConflict, CodeSession, ContextCapacity, Dependency, MissingBlock,
    StaleRequest, Task, Trigger, Workspace,
)
from moyuan_code.demo import init_checkout
from moyuan_code.session import REFERENCE_HEADER


A = "a:entry"
B = "b:entry"
COMMON = "shared:common"
LEAF = "shared:leaf"
PATHS = ("a.py", "b.py", "shared.py")
EDGES = (
    Dependency(A, COMMON, "A needs the shared contract"),
    Dependency(B, COMMON, "B needs the shared contract"),
    Dependency(COMMON, LEAF, "cycle part one"),
    Dependency(LEAF, COMMON, "cycle part two"),
)


class PagingTests(unittest.TestCase):
    def setUp(self):
        owned = TemporaryDirectory()
        self.addCleanup(owned.cleanup)
        self.root = Path(owned.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo / "a.py").write_text("def entry():\n    return 'a'\n", encoding="utf-8")
        (self.repo / "b.py").write_text("def entry():\n    return 'b'\n", encoding="utf-8")
        (self.repo / "shared.py").write_text(
            "def common():\n    return leaf()\n\ndef leaf():\n    return common()\n", encoding="utf-8",
        )
        init_checkout(self.repo)
        self.requests = []

    def session(self, can_read=PATHS.__contains__, dependencies=EDGES, **options):
        workspace = Workspace(self.repo, PATHS, can_read=can_read, dependencies=dependencies)
        return CodeSession(workspace, self.root / "code.db", principal="test", **options)

    def send(self, messages, output):
        refs = next(msg["content"] for msg in messages if msg["content"].startswith(REFERENCE_HEADER))
        blocks = json.loads(refs[len(REFERENCE_HEADER):])["blocks"]
        self.requests.append((blocks, output))
        return "received"

    def turn(self, code, task="task", *, send=None):
        return code.dispatch(
            task, trigger=Trigger.EDIT, system="Inspect the working tree.",
            request="Read current code.", send=send or self.send,
        )

    def test_switch_keeps_shared_contract_despite_cycle(self):
        code = self.session()
        code.save_task(Task("task", "Edit both callers", (A, B)))
        code.save_task(Task("other", "Edit only B", (B,)))
        first = self.turn(code)
        blocks, _ = self.requests[0]
        self.assertEqual(len(blocks), len({entry["id"] for entry in blocks}))
        self.assertEqual({entry["id"]: entry["level"] for entry in blocks},
                         {A: "L3", B: "L3", COMMON: "L1", LEAF: "L1"})
        second = self.turn(code, "other")
        self.assertEqual(first.audit["pages"][COMMON], second.audit["pages"][COMMON])
        self.assertEqual(second.audit["page_out"], [A])
        self.assertEqual(set(second.audit["pages"]), {B, COMMON, LEAF})

    def test_source_promotion_keeps_reverse_caller_out_of_working_set(self):
        code = self.session()
        revision = code.save_task(Task("task", "Inspect A", (A,)))
        baseline = self.turn(code)
        self.assertEqual(baseline.audit["pages"][LEAF]["level"], "L1")
        code.save_task(Task("task", "Repair A", (A,), source_symbols=(COMMON, LEAF)),
                       expected_revision=revision)
        repaired = self.turn(code)
        self.assertEqual(set(repaired.audit["pages"]), {A, COMMON, LEAF})
        self.assertEqual(repaired.audit["omitted_source_symbols"], [])
        self.assertEqual({entry["id"] for entry in repaired.audit["detail_changes"]}, {COMMON, LEAF})

    def test_property_accessors_and_overloads_have_distinct_source_blocks(self):
        (self.repo / "a.py").write_text(
            "from typing import overload\n"
            "class Handler:\n"
            "    @property\n"
            "    def value(self):\n"
            "        return self._value\n"
            "    @value.setter\n"
            "    def value(self, value):\n"
            "        self._value = value\n"
            "    @overload\n"
            "    def dispatch(self, value: int) -> int: ...\n"
            "    @overload\n"
            "    def dispatch(self, value: str) -> str: ...\n"
            "    def dispatch(self, value):\n"
            "        return value\n",
            encoding="utf-8",
        )
        code = self.session()
        code.save_task(Task("task", "Inspect descriptors and overloads",
                            ("a:Handler.value", "a:Handler.value@setter", "a:Handler.dispatch",
                             "a:Handler.dispatch@overload[1]", "a:Handler.dispatch@overload[2]")))
        self.turn(code)
        blocks = {entry["id"]: entry["source"] for entry in self.requests[0][0]}
        self.assertIn("return self._value", blocks["a:Handler.value"])
        self.assertIn("@value.setter", blocks["a:Handler.value@setter"])
        self.assertIn("return value", blocks["a:Handler.dispatch"])
        self.assertIn("value: int", blocks["a:Handler.dispatch@overload[1]"])
        self.assertIn("value: str", blocks["a:Handler.dispatch@overload[2]"])

    def test_requested_file_has_one_body_and_uses_current_bytes_on_resume(self):
        code = self.session()
        code.save_task(Task("task", "Repair A", (A,), source_paths=("a.py", "a.py")))
        first = self.turn(code)
        blocks = {entry["id"]: entry for entry in self.requests[-1][0]}
        self.assertEqual(blocks[A]["source_ref"], "file/a.py")
        self.assertNotIn("source", blocks[A])
        self.assertEqual([b["id"] for b in blocks.values() if b["path"] == "a.py" and "source" in b],
                         ["file/a.py"])
        self.assertEqual(first.audit["source_paths"], ["a.py"])
        path = self.repo / "a.py"
        path.write_text("def entry():\n    return 'current'\n", encoding="utf-8")
        second = self.turn(self.session())
        sources = [b["source"] for b in self.requests[-1][0] if b["path"] == "a.py" and "source" in b]
        self.assertEqual(sources, [path.read_bytes().decode("utf-8")])
        self.assertEqual({entry["id"] for entry in second.audit["source_changes"]}, {A, "file/a.py"})

    def test_nested_l3_uses_a_reference_to_the_containing_source(self):
        (self.repo / "a.py").write_text(
            "class Handler:\n    def dispatch(self):\n        return 'ok'\n", encoding="utf-8",
        )
        code = self.session()
        code.save_task(Task("task", "Inspect handler", ("a:Handler", "a:Handler.dispatch")))
        self.turn(code)
        blocks = {entry["id"]: entry for entry in self.requests[-1][0]}
        self.assertEqual(blocks["a:Handler.dispatch"]["source_ref"], "a:Handler")
        self.assertNotIn("source", blocks["a:Handler.dispatch"])
        self.assertIn("def dispatch(self)", blocks["a:Handler"]["source"])

    def test_withdrawn_file_access_removes_optional_requested_source(self):
        allowed = set(PATHS)
        code = self.session(can_read=allowed.__contains__)
        code.save_task(Task("task", "Inspect A and B", (A,), source_paths=("b.py",)))
        first = self.turn(code)
        self.assertIn("file/b.py", first.audit["pages"])
        allowed.remove("b.py")
        second = self.turn(code)
        self.assertEqual(second.audit["omitted_source_paths"], ["b.py"])
        self.assertIn("file/b.py", second.audit["page_out"])
        self.assertFalse(any(entry["path"] == "b.py" for entry in self.requests[-1][0]))

    def test_authority_revoked_while_assembling(self):
        allowed = set(PATHS)

        def revoke(_messages):
            allowed.discard("shared.py")
            return 128

        code = self.session(can_read=allowed.__contains__, count_messages=revoke)
        code.save_task(Task("task", "Edit A", (A,)))
        with self.assertRaises(StaleRequest):
            self.turn(code)
        self.assertEqual(code.audits()[0]["status"], "rejected")
        with self.assertRaises(MissingBlock):
            self.turn(code)
        self.assertEqual(self.requests, [])

    def test_rejects_dirty_file_change_after_render_before_transport(self):
        def editing_counter(_messages):
            (self.repo / "a.py").write_text("def entry(x):\n    return x\n", encoding="utf-8")
            return 128

        code = self.session(count_messages=editing_counter)
        code.save_task(Task("task", "Edit A", (A,)))
        with self.assertRaises(StaleRequest):
            self.turn(code)
        self.assertEqual(self.requests, [])
        turn = self.turn(self.session())
        self.assertEqual(turn.audit["source_changes"], [])
        self.assertIn("def entry(x):", self.requests[0][0][0]["source"])

    def test_budget_rejects_required_set(self):
        code = self.session(
            config=PagerConfig(hard_tokens=1_024, normal_tokens=1_024, large_tokens=1_024,
                               output_reserve=256),
            count_messages=lambda _: 900,
        )
        code.save_task(Task("task", "Edit A", (A,)))
        with self.assertRaises(ContextCapacity) as result:
            self.turn(code)
        self.assertEqual((result.exception.required, result.exception.available), (900, 768))
        self.assertEqual(self.requests, [])

    def test_free_paging_grows_evicts_and_restores_by_task(self):
        # One byte per test token makes the admission boundary deterministic.
        def counter(messages):
            return sum(len(m["content"].encode()) + 16 for m in messages) + 16

        for path in PATHS:
            with (self.repo / path).open("a", encoding="utf-8") as handle:
                handle.write("# " + path[0] * 90_000 + "\n")
        code = self.session(count_messages=counter)
        revision = code.save_task(Task("task", "Repair A", (A,)))
        small = self.turn(code).audit
        self.assertLess(small["input_tokens"], 32_768)
        self.assertEqual(small["active_limit"], 262_144)
        for path in ("a.py", "b.py", "a.py", "shared.py"):
            revision = code.save_task(Task("task", "Repair A", (A,), source_paths=(path,)),
                                      expected_revision=revision)
            large = self.turn(code).audit
            self.assertGreater(large["input_tokens"], 32_768)
            self.assertLessEqual(large["input_tokens"] + large["output_reserve"], 262_144)
        self.assertEqual(large["source_paths"], ["shared.py", "a.py"])
        self.assertIn("file/b.py", large["page_out"])

        code.save_task(Task("other", "Repair B", (B,)))
        self.assertEqual(self.turn(code, "other").audit["source_paths"], [])
        allowed = {"a.py", "b.py"}
        resumed = self.session(can_read=allowed.__contains__, count_messages=counter, dependencies=())
        resumed.save_task(Task("task", "Resume A", (A,)), expected_revision=revision)
        with (self.repo / "a.py").open("a", encoding="utf-8") as handle:
            handle.write("# new worktree bytes\n")
        restored = self.turn(resumed).audit
        self.assertEqual(restored["source_paths"], ["a.py"])
        self.assertIn("new worktree bytes", next(b["source"] for b in self.requests[-1][0]
                                                  if b["id"] == "file/a.py"))

    def test_fallback_counts_bytes_and_reserves_output_before_prefetch(self):
        for path in ("a.py", "b.py"):
            with (self.repo / path).open("a", encoding="utf-8") as handle:
                handle.write("# " + "墨" * 50_000 + "\n")
        code = self.session()
        code.save_task(Task("task", "Inspect B", (A,), source_paths=("b.py",),
                            prefetch_paths=("a.py",)))
        admitted = self.turn(code).audit
        self.assertEqual(admitted["source_paths"], ["b.py"])
        self.assertGreater(admitted["budget_input"], 150_000)
        self.assertLessEqual(admitted["budget_input"] + admitted["output_reserve"], 262_144)

    def test_host_cannot_raise_the_code_ceiling_beyond_256k(self):
        cfg = PagerConfig(hard_tokens=1_000_000)
        input_size = 262_144 - cfg.output_reserve
        code = self.session(config=cfg, count_messages=lambda _: input_size)
        code.save_task(Task("task", "Inspect A", (A,)))
        at_capacity = self.turn(code).audit
        self.assertEqual(at_capacity["budget_input"] + at_capacity["output_reserve"], 262_144)
        input_size += 1
        with self.assertRaises(ContextCapacity):
            self.turn(code)
        self.assertEqual(len(self.requests), 1)

    def test_transport_error_preserves_active_working_set(self):
        code = self.session()
        code.save_task(Task("task", "Edit A", (A,)))
        code.save_task(Task("other", "Edit B", (B,)))

        def fail(_messages, _output):
            self.assertEqual(code.audits()[-1]["status"], "prepared")
            raise OSError("local receiver unavailable")

        self.turn(code)
        with self.assertRaises(OSError):
            self.turn(code, "other", send=fail)
        self.assertEqual(code.audits()[-1]["status"], "transport-error")
        retried = self.turn(code, "other")
        self.assertEqual(retried.audit["previous_task"], "task")
        self.assertEqual(retried.audit["page_out"], [A])

    def test_checkpoint_compare_and_swap_and_principal_binding(self):
        code = self.session()
        revision = code.save_task(Task("task", "Edit A", (A,)))
        reopened = self.session()
        self.assertEqual(reopened.load_task("task")[1], revision)
        reopened.save_task(Task("task", "Edit B", (B,)), expected_revision=revision)
        with self.assertRaises(CheckpointConflict):
            code.save_task(Task("task", "Stale plan", (A,)), expected_revision=revision)
        with self.assertRaises(PermissionError):
            CodeSession(code.workspace, self.root / "code.db", principal="other")

    def test_declines_existing_database_with_an_unrelated_schema(self):
        path = self.root / "code.db"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE my_receipts (id TEXT)")
            db.execute("INSERT INTO my_receipts VALUES ('original')")
        with self.assertRaises(ValueError):
            self.session()
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT id FROM my_receipts").fetchall(), [("original",)])
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "delete")


if __name__ == "__main__":
    unittest.main()
