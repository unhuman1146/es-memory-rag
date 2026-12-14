"""Attribute the same 120 normal calls per process, retaining every joined phase sample."""
import io
import json
import sqlite3
import sys
import tempfile
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from time import perf_counter_ns as clock
from unittest.mock import patch

from context_sqlite_probe import ROOT, run
from moyuan import MemoryService
from moyuan.adapters.chat_path import ChatPath
from moyuan.retrieval import ScopeAdapter
from moyuan.scripts.memory_engine import MemoryEngine


class Timeline:
    active = False

    def __init__(self):
        self.rows = []

    def begin(self):
        self.state = self.inject = self.inject_end = self.commit = self.commit_end = 0
        self.authority_ns = self.depth = self.commits = 0
        self.active = True

    def end(self, start, total):
        self.active = False
        end = start + round(total * 1e6)
        assert self.commits == 1 and self.depth == 0
        assert start < self.state < self.inject < self.inject_end < self.commit < self.commit_end < end
        ns = dict(lock_and_entry=self.state-start, state_and_setup=self.inject-self.state,
                  authority=self.authority_ns, retrieval_render=self.inject_end-self.inject-self.authority_ns,
                  receipt_prepare_sql=self.commit-self.inject_end, sync_commit=self.commit_end-self.commit,
                  after_commit=end-self.commit_end)
        assert min(ns.values()) >= 0 and sum(ns.values()) == end-start
        self.rows.append({k:v/1e6 for k,v in ns.items()} | {'total':total})

    def authority_method(self, method):
        def measured(*args, **kwargs):
            if not self.active or self.depth:
                return method(*args, **kwargs)
            self.depth += 1
            start = clock()
            try:
                return method(*args, **kwargs)
            finally:
                self.authority_ns += clock()-start
                self.depth -= 1
        return measured


def measure():
    log = Timeline()
    connect = sqlite3.connect
    class Connection(sqlite3.Connection):
        def __exit__(self, *exc):
            if not log.active or not self.in_transaction:
                return super().__exit__(*exc)
            log.commits += 1
            log.commit = clock()
            try:
                return super().__exit__(*exc)
            finally:
                log.commit_end = clock()
    resume, inject = MemoryService._resume_logical_erasures, ChatPath.inject
    def state(*args, **kwargs):
        if log.active:
            log.state = clock()
        return resume(*args, **kwargs)
    def search(*args, **kwargs):
        if not log.active:
            return inject(*args, **kwargs)
        log.inject = clock()
        try:
            return inject(*args, **kwargs)
        finally:
            log.inject_end = clock()
    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=ROOT/'.agent-tmp') as tmp:
        stack.enter_context(patch('sqlite3.connect', lambda *a,**kw: connect(*a,factory=Connection,**kw)))
        stack.enter_context(patch.object(MemoryService, '_resume_logical_erasures', state))
        stack.enter_context(patch.object(ChatPath, 'inject', search))
        for obj, name in ((ChatPath,'_authority_batch'),(ChatPath,'_authority_reason'),
                          (ScopeAdapter,'_hydrate'),(MemoryEngine,'injection_allowed')):
            stack.enter_context(patch.object(obj,name, log.authority_method(getattr(obj,name))))
        with redirect_stdout(io.StringIO()) as output:
            measured = run(Path(tmp)/'probe.db', observer=log)
        assert 'verified receipt delta 396' in output.getvalue()
        assert measured['normal'] == [r['total'] for r in log.rows] and len(log.rows)==120
    return log.rows


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(measure()), encoding='utf8')
