"""Replay the cross-file receipt change through the released SDK and a loopback receiver."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import unittest
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from zipfile import ZipFile

from moyuan import AIHub, ModelEndpoint, __version__ as core_version

from .index import Dependency, Workspace, fingerprint, json_text
from .scheduler import Task
from .session import CodeSession, REFERENCE_HEADER, Trigger

VERSION = "2.4.7+ctxreuse.3"
WHEEL_SHA = "91e061aee1e699912064c582b847ff4282a4231aa4aac53544a021980a877697"
SERVICE = "moyuan.service:MemoryService.delivered"
CALLER = "moyuan.ai_hub:MemoryAgent.acknowledge_delivery"
PUBLIC_TEST = "receipt_contract_test:ReceiptContract.test_acknowledgement"
IDENTITY = "moyuan.contracts:HumanMessage.__post_init__"
OLD_SIGNATURE = "def delivered(self, scope, author, receipt, transport_id):"
NEW_SIGNATURE = "def delivered(self, scope, author, receipt, *, transport_id):"
PATHS = ("moyuan/service.py", "moyuan/ai_hub.py", "moyuan/contracts.py", "receipt_contract_test.py")
DEPENDENCIES = (
    Dependency(CALLER, SERVICE, "宿主给 MemoryAgent 注入的 memory 是 MemoryService"),
    Dependency(PUBLIC_TEST, CALLER, "公开测试经过 MemoryAgent.acknowledge_delivery 确认回执"),
)
SYSTEM = "辅助审查当前 Python 工程。使用工作区证据，保留回执身份隔离与同步提交约束。"


def clean_env() -> dict[str, str]:
    return {
        key: value for key, value in os.environ.items()
        if not key.startswith(("GIT_", "PYTHON"))
    }


def git(root: Path, *args: str) -> str:
    env = clean_env()
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GIT_AUTHOR_NAME="Moyuan Code Demo", GIT_AUTHOR_EMAIL="demo@example.invalid",
               GIT_COMMITTER_NAME="Moyuan Code Demo", GIT_COMMITTER_EMAIL="demo@example.invalid")
    return subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "commit.gpgSign=false",
         "-C", str(root), *args],
        env=env, check=True, capture_output=True, encoding="utf-8", timeout=30,
    ).stdout.strip()


def init_checkout(root: Path) -> None:
    git(root, "init", "--quiet", "--template=", "--initial-branch=demo")
    git(root, "add", "--all")
    git(root, "commit", "--quiet", "-m", "Pinned receipt demo sources")


def prepare_checkout(wheel: Path, checkout: Path) -> None:
    if core_version != VERSION or fingerprint(wheel.read_bytes()) != WHEEL_SHA:
        raise ValueError(f"the demo requires the released core {VERSION}")
    checkout.mkdir()
    with ZipFile(wheel) as archive:
        # The publisher fingerprint pins these paths and their contents.
        files = [name for name in archive.namelist() if name.startswith("moyuan/")]
        archive.extractall(checkout, members=files)
    shutil.copyfile(Path(__file__).with_name("demo_receipt_test.py"), checkout / PATHS[-1])
    init_checkout(checkout)


@contextmanager
def receiver():
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions" or self.headers.get("Authorization"):
                self.send_error(400)
                return
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 262_144:
                self.send_error(413)
                return
            captured.append(self.rfile.read(size))
            body = b'{"choices":[{"message":{"role":"assistant","content":"recorded locally"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            endpoint = ModelEndpoint(
                "local-capture", f"http://127.0.0.1:{server.server_port}/v1",
                "offline-receipt-replay", timeout=5, max_retries=0,
            )
            hub = AIHub([endpoint])
            yield hub, captured
        finally:
            server.shutdown()
            thread.join()


def change_once(path: Path, before: str, after: str) -> None:
    data = path.read_bytes()
    original = before.encode("utf-8")
    if data.count(original) != 1:
        raise ValueError(f"expected exactly one edit location in {path.name}")
    path.write_bytes(data.replace(original, after.encode("utf-8"), 1))


def public_test(checkout: Path, work: Path, phase: str) -> dict:
    env = clean_env()
    env.update(TMP=str(work), TEMP=str(work), TMPDIR=str(work))
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "unittest", "-v", "receipt_contract_test"],
        cwd=checkout, env=env, capture_output=True, encoding="utf-8", timeout=30,
    )
    transcript = result.stdout + result.stderr
    transcript = transcript.replace(str(checkout), "<worktree>")
    return {"phase": phase, "exit_code": result.returncode, "transcript": transcript}


def _pages(body: dict) -> dict:
    content = next(
        msg["content"] for msg in body["messages"] if msg["content"].startswith(REFERENCE_HEADER)
    )
    return {entry["id"]: entry for entry in json.loads(content[len(REFERENCE_HEADER):])["blocks"]}


def replay(wheel: Path, work: Path) -> dict:
    checkout = work / "checkout"
    prepare_checkout(wheel, checkout)
    db = work / "code.sqlite3"

    def new_session():
        workspace = Workspace(checkout, PATHS, can_read=PATHS.__contains__, dependencies=DEPENDENCIES)
        return CodeSession(workspace, db, principal="receipt-demo")

    code = new_session()
    task = Task(
        "receipt", "将送达回执的 transport_id 改为仅限关键字参数，修复调用方。",
        (SERVICE,),
        ("回执返回前同步落盘。错误归属不可确认。正确归属只能确认一次。",),
        ("已建立公开回执用例。",),
    )
    revision = code.save_task(task)
    code.save_task(Task("identity", "检查消息事件的身份与时间约束。", (IDENTITY,)))
    tests = [public_test(checkout, work, "before_edit")]
    check = unittest.TestCase()
    check.assertEqual(tests[-1]["exit_code"], 0, tests[-1]["transcript"])
    rounds = []

    with receiver() as (hub, captured):
        def dispatch(session: CodeSession, name: str, trigger: Trigger, message: str) -> dict:
            turn = session.dispatch(
                name, trigger=trigger, system=SYSTEM, request=message,
                send=lambda messages, output: hub.complete(messages, temperature=0, max_tokens=output),
            )
            check.assertEqual(len(captured), len(rounds) + 1)
            raw = captured[-1]
            body = json.loads(raw)
            payload = {key: body[key] for key in ("messages", "max_tokens")}
            check.assertEqual(turn.audit["payload_sha256"], fingerprint(json_text(payload).encode()))
            check.assertLessEqual(turn.audit["budget_input"] + body["max_tokens"], turn.audit["active_limit"])
            pages = _pages(body)
            check.assertEqual(set(pages), set(turn.audit["pages"]))
            for key, ref in pages.items():
                check.assertEqual(ref["level"], turn.audit["pages"][key]["level"])
                check.assertEqual(ref["sha256"], turn.audit["pages"][key]["sha256"])
                if ref["level"] == "L3":
                    check.assertEqual(fingerprint(ref["source"].encode()), ref["sha256"])
            rounds.append({"audit": turn.audit, "http_body_sha256": fingerprint(raw), "http_body": body})
            return pages

        first = dispatch(code, "receipt", Trigger.EDIT, "查看回执实现和调用契约。")
        check.assertEqual(first[SERVICE]["contract"], OLD_SIGNATURE)
        check.assertEqual(first[CALLER]["level"], "L1")
        check.assertNotIn("source", first[CALLER])
        check.assertNotIn(PUBLIC_TEST, first)

        change_once(checkout / PATHS[0], OLD_SIGNATURE, NEW_SIGNATURE)
        revision_after_edit = git(checkout, "status", "--porcelain")
        check.assertEqual(revision_after_edit.strip(), "M moyuan/service.py")
        tests.append(public_test(checkout, work, "after_signature_edit"))
        check.assertEqual(tests[-1]["exit_code"], 1)
        check.assertIn("TypeError: MemoryService.delivered()", tests[-1]["transcript"])
        check.assertIn("takes 4 positional arguments but 5 were given", tests[-1]["transcript"])
        task = replace(task, progress=("公开回执用例失败：调用方传入了位置参数。",),
                       failing_test=PUBLIC_TEST)
        revision = code.save_task(task, expected_revision=revision)
        failed = dispatch(code, "receipt", Trigger.TEST_FAILED, "根据刚失败的公开测试检查调用链。")
        check.assertEqual(failed[SERVICE]["contract"], NEW_SIGNATURE)
        check.assertEqual(failed[CALLER]["level"], "L3")
        check.assertIn("self.memory.delivered(scope, author, receipt, transport_id)", failed[CALLER]["source"])
        check.assertEqual(failed[PUBLIC_TEST]["level"], "L3")
        check.assertIn({"id": CALLER, "from": "L1", "to": "L3"},
                       rounds[-1]["audit"]["detail_changes"])

        switched = dispatch(code, "identity", Trigger.SWITCH, "暂时转到消息身份校验。")
        check.assertEqual(set(switched), {IDENTITY})
        check.assertEqual(set(rounds[-1]["audit"]["page_out"]), {SERVICE, CALLER, PUBLIC_TEST})

        restored = new_session()
        check.assertEqual(restored.load_task("receipt"), (task, revision))
        resumed = dispatch(restored, "receipt", Trigger.RESUME, "切回回执修改，继续处理之前的失败。")
        check.assertEqual(resumed, failed)
        check.assertEqual(set(rounds[-1]["audit"]["page_in"]), {SERVICE, CALLER, PUBLIC_TEST})
        check.assertIn(task.goal, str(rounds[-1]["http_body"]["messages"]))
        check.assertIn("公开回执用例失败", str(rounds[-1]["http_body"]["messages"]))

        change_once(
            checkout / PATHS[1],
            "self.memory.delivered(scope, author, receipt, transport_id)",
            "self.memory.delivered(scope, author, receipt, transport_id=transport_id)",
        )
        tests.append(public_test(checkout, work, "after_caller_fix"))
        check.assertEqual(tests[-1]["exit_code"], 0, tests[-1]["transcript"])
        fixed = replace(task, progress=("调用方改用关键字参数，公开回执用例通过。",), failing_test=None)
        restored.save_task(fixed, expected_revision=revision)
        verified = dispatch(restored, "receipt", Trigger.VERIFY, "复核修复结果和剩余契约。")
        check.assertEqual(verified[SERVICE]["contract"], NEW_SIGNATURE)
        check.assertEqual(verified[CALLER]["level"], "L1")
        check.assertNotIn(PUBLIC_TEST, verified)

    current_requests = [json_text(row["http_body"]) for row in rounds[1:]]
    stale = sum(OLD_SIGNATURE in body for body in current_requests)
    check.assertEqual(stale, 0)
    audits = restored.audits()
    check.assertEqual([row["status"] for row in audits], ["received"] * len(rounds))
    check.assertEqual([row["request_id"] for row in audits],
                      [row["audit"]["request_id"] for row in rounds])
    check.assertEqual(fingerprint(wheel.read_bytes()), WHEEL_SHA)
    return {
        "core": VERSION, "wheel_sha256": WHEEL_SHA,
        "transport": "SDK AIHub -> loopback HTTP recorder",
        "model_inference": False, "token_counts": "core estimator over request messages",
        "base_commit": git(checkout, "rev-parse", "HEAD"),
        "uncommitted_signature_edit": revision_after_edit,
        "verification_diff": git(checkout, "diff", "--no-ext-diff", "--no-color", "HEAD", "--", *PATHS),
        "public_test_runs": tests, "stale_signature_after_edit": stale, "rounds": rounds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path, help="released core wheel")
    parser.add_argument("--output", required=True, type=Path, help="demo evidence JSON path")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="receipt-demo-", dir=output.parent) as tmp:
        result = replay(args.wheel.resolve(), Path(tmp))
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(result['rounds'])} HTTP requests; {result['stale_signature_after_edit']} stale signatures")
    for row in result["public_test_runs"]:
        print(f"{row['phase']}: exit {row['exit_code']}")
    print(output)


if __name__ == "__main__":
    main()
