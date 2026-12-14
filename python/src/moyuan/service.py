"""Host-neutral facade: intake -> durable queue -> curator -> engine -> context.

All human intake is journaled even when the host never generates a reply.
Assistant text is a separate archive, never new human evidence.
"""
from dataclasses import asdict
import contextvars
import hashlib
import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone, timedelta
from .contracts import HumanMessage, Context, StateOverflow, stable_id
from .curator import ConservativeCurator, validate_facts
from .storage import Store, compact
from .state import empty_state, render_state, update_state, observe_mood, mood_at
from .retrieval import LocalLexicalAdapter, ScopeAdapter
from .adapters.chat_path import ChatPath
from .adapters.sync import sync_once
from .version import __version__


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


class MemoryService:
    def __init__(self, path, *, curator=None, adapter_factory=None, clock=time.time, erasure_backend_id=None):
        self.store, self.clock = Store(path), clock
        self.curator = curator or ConservativeCurator()
        self.adapter_factory = adapter_factory
        if erasure_backend_id is not None and (not isinstance(erasure_backend_id, str)
                or not erasure_backend_id.strip() or adapter_factory is None):
            raise ValueError('erasure_backend_id requires a named adapter')
        self._named_factory = adapter_factory
        self._backend_name = erasure_backend_id
        self._anonymous_factories = []
        self._stop, self._wake = threading.Event(), threading.Event()
        self._thread = None
        self._worker_error = ''
        self._last_sync = 0.0
        self._last_erasure = None  # the monotonic clock may start near zero
        # Complete interrupted authority deletion before accepting new data.
        # Sidecar/custom adapter cleanup is retried by the worker, without
        # requiring model construction during startup.
        with self.store.lock(), self.store.engine() as engine:
            self._resume_logical_erasures(engine)

    def ingest(self, message: HumanMessage, *, replay_window=0, origin='human'):
        """Journal one input. ``origin='human'`` ONLY for host-verified human messages.

        Deduplication is by the host's event ID. Two different event IDs with
        the same text are two messages ("哈哈" said twice is kept twice). A host
        that cannot supply a stable transport ID may pass ``replay_window``
        seconds to also treat same-text input from the same person as a replay.

        ``origin='tool'`` is for text a model wrote (for example MCP
        ``memory.remember``). It never changes relationship state, boundaries
        or mood, and its curated facts wait for operator approval.
        """
        if origin not in ('human', 'tool'):
            raise ValueError('origin must be human or tool')
        if not isinstance(replay_window, (int, float)) or isinstance(replay_window, bool) or not 0 <= replay_window <= 86400:
            raise ValueError('replay_window must be 0..86400 seconds')
        digest = stable_id(' '.join(message.text.split()))
        with self.store.lock(), self.store.engine() as engine:
            db = engine.db
            self._resume_logical_erasures(engine)
            with db:
                old = db.execute('SELECT key FROM my_inbox WHERE key=?', (message.key,)).fetchone()
                if not old and replay_window:
                    # Only same-origin input can be a replay: model-written text
                    # must never swallow the human's own words (or vice versa).
                    old = db.execute('SELECT key FROM my_inbox WHERE owner=? AND digest=? AND origin=? AND at>=? AND at<=? LIMIT 1',
                                     (message.owner, digest, origin, message.at - replay_window, message.at + replay_window)).fetchone()
                if old:
                    return {'status': 'duplicate', 'key': old['key']}
                db.execute('INSERT INTO my_inbox(key,owner,payload,digest,at,origin) VALUES(?,?,?,?,?,?)',
                           (message.key, message.owner, encode(asdict(message)), digest, message.at, origin))
                if origin != 'human':
                    self._wake.set()
                    return {'status': 'queued', 'key': message.key, 'review_required': True}
                state, mood, revision, blocked = self._state(db, message.owner)
                try:
                    if blocked:
                        replay = empty_state()
                        # Replay in arrival order (rowid), exactly as live updates
                        # were applied; equal timestamps must not reorder a
                        # "release -> re-forbid" pair by hash.
                        for saved in db.execute("SELECT payload FROM my_inbox WHERE owner=? AND status!='erased' AND origin='human' ORDER BY rowid", (message.owner,)):
                            replay = update_state(replay, json.loads(saved[0])['text'], enforce_limit=False)
                        updated = update_state(replay, '')
                        blocked = 0
                    else:
                        updated = update_state(state, message.text)
                except StateOverflow:
                    updated, blocked = state, 1
                previous_mood = mood
                mood = observe_mood(message.text, mood, message.at)
                if mood is not previous_mood and mood:
                    mood['source'] = message.key
                if updated != state or revision == 0 or mood != previous_mood:
                    revision += 1
                    db.execute('INSERT OR REPLACE INTO my_state_history VALUES(?,?,?,?)',
                               (message.owner, revision, message.key, encode({'state': updated, 'mood': mood})))
                db.execute('INSERT OR REPLACE INTO my_state VALUES(?,?,?,?,?)',
                           (message.owner, encode(updated), encode(mood), revision, blocked))
        self._wake.set()
        return {'status': 'queued', 'key': message.key, 'state_blocked': bool(blocked)}

    @staticmethod
    def _state(db, owner):
        row = db.execute('SELECT * FROM my_state WHERE owner=?', (owner,)).fetchone()
        return (json.loads(row['value']), json.loads(row['mood']), row['revision'], row['blocked']) if row else (empty_state(), None, 0, 0)

    def process_one(self):
        """Bounded leased job, retryable after crash. Network is outside writer lock."""
        token = uuid.uuid4().hex
        with self.store.lock(), self.store.engine() as engine:
            db, now = engine.db, self.clock()
            self._resume_logical_erasures(engine)
            with db:
                if db.execute("SELECT 1 FROM my_inbox WHERE status='processing' AND lease>=?", (now,)).fetchone():
                    return False  # one curator globally per database, including multiple hosts
                # Arrival order matches live state, regardless of source timestamps.
                row = db.execute("SELECT * FROM my_inbox WHERE status='pending' OR (status='processing' AND lease<?) ORDER BY rowid LIMIT 1", (now,)).fetchone()
                if not row:
                    return False
                row = dict(row)
                db.execute("UPDATE my_inbox SET status='processing',lease=?,token=?,attempts=attempts+1 WHERE key=?", (now + 120, token, row['key']))
        try:
            message = HumanMessage(**json.loads(row['payload']))
            facts = json.loads(row['proposal']) if row['proposal'] is not None else validate_facts(self.curator.extract(message), message)
            with self.store.lock(), self.store.engine() as engine:
                self._resume_logical_erasures(engine)
                current = engine.db.execute('SELECT * FROM my_inbox WHERE key=?', (row['key'],)).fetchone()
                if not current or current['token'] != token or current['status'] != 'processing':
                    return True  # forgotten or reclaimed while the model was working
                human = row.get('origin', 'human') == 'human'
                with engine.db:
                    engine.db.execute('UPDATE my_inbox SET proposal=? WHERE key=?', (encode(facts), row['key']))
                    # Model-written input is never self-certifying: curate, then hold for approval.
                    if (getattr(self.curator, 'requires_review', False) or not human) and row['proposal'] is None:
                        engine.db.execute("UPDATE my_inbox SET status='review',token=NULL WHERE key=?", (row['key'],))
                        return True
                with engine.db:
                    engine.db.execute('BEGIN IMMEDIATE')
                    self._apply_facts(engine, message, facts, human=human)
                    engine.db.execute("UPDATE my_inbox SET status='done',token=NULL,error='' WHERE key=?", (row['key'],))
                self._sync(engine)
        except Exception as exc:
            with self.store.lock(), self.store.engine() as engine:
                with engine.db:
                    # Error class only: provider errors can contain keys or message text.
                    engine.db.execute("UPDATE my_inbox SET status=CASE WHEN attempts>=3 THEN 'dead' ELSE 'pending' END,error=?,token=NULL WHERE key=? AND token=?", (type(exc).__name__, row['key'], token))
        return True

    def _apply_facts(self, engine, message, facts, *, human=True):
        actions, updates, seen = [], [], set()
        for index, fact in enumerate(facts):
            # One-valued predicates version; preferences coexist, including two objects.
            slot = stable_id(fact['predicate'], '' if fact['cardinality'] == 'one' else fact['object'])
            if slot in seen:
                continue  # ambiguous same-turn corrections require a new explicit statement
            seen.add(slot)
            old = engine.db.execute('SELECT * FROM my_facts WHERE owner=? AND slot=? AND active=1', (message.owner, slot)).fetchone()
            same = old and json.loads(old['value']) == {k: fact[k] for k in ('predicate', 'object', 'negated')}
            live = engine.row(old['memory_id']) if old else None
            committed = engine.row(stable_id(message.key, index))
            if committed:
                # Also recovers a 2.4.4 engine commit whose ledger was never
                # committed. Never redirect a completed event to another ID.
                mid = committed['id']
                actions.append({'kind': 'remind', 'id': mid})
            elif same and live and not live['purged'] and live['profile'] != 'archived':
                mid = old['memory_id']
                actions.append({'kind': 'remind', 'id': mid})
            else:
                mid = stable_id(message.key, index)
                atomic = {k: fact[k] for k in ('predicate', 'object', 'negated')}
                atomic.update(subject=message.author, time=None, source_ids=[message.key], core=True)
                action = {'kind': 'add', 'id': mid, 'body': fact['evidence'], 'facts': [atomic],
                          'curve': 'observation' if fact['predicate'] == '原话' else 'fact'}
                explicit_mood = observe_mood(message.text, None, message.at) if human else None
                if explicit_mood:
                    action['emotion'] = {'valence': explicit_mood['valence'], 'arousal': explicit_mood['arousal'], 'confidence': 1.0}
                actions.append(action)
            updates.append((slot, mid, fact))
        event = dict(id=message.key, kind='human_message', peer_id=message.owner, sender_id=message.owner,
                     visibility='private', content=message.text, actions=actions)
        # A distinct host event that changes a fact is never a replay, even when
        # its text matches a message inside dedup_seconds ("上海 → 北京 → 上海").
        # Pure reminders keep the engine's window, so a repeat reinforces once.
        content_dedup = all(action['kind'] == 'remind' for action in actions)
        engine.process_event(event, message.at, content_dedup=content_dedup)
        for slot, mid, fact in updates:
            current = engine.row(mid)
            if not current or current['owner'] != message.owner:
                raise ValueError('fact target missing from authority')
            previous_ids = [r[0] for r in engine.db.execute(
                'SELECT memory_id FROM my_facts WHERE owner=? AND slot=? AND active=1 AND memory_id!=?',
                (message.owner, slot, mid))]
            for previous in previous_ids:
                engine.db.execute('UPDATE my_facts SET active=0 WHERE owner=? AND memory_id=?', (message.owner, previous))
                engine.db.execute("UPDATE memories SET profile='archived',revision=revision+1 WHERE id=? AND profile!='archived'", (previous,))
                if engine.row(previous):  # 2.4.3 databases may hold a dangling pointer
                    engine._queue(previous)
            engine.db.execute('INSERT OR REPLACE INTO my_facts VALUES(?,?,?,?,?,1)',
                              (message.owner, slot, mid, encode({k: fact[k] for k in ('predicate', 'object', 'negated')}), message.key))

    def _sync(self, engine):
        if self.adapter_factory:
            adapter = self._make_adapter(engine)
            try:
                return sync_once(engine, adapter, limit=8)
            finally:
                self._close_adapter(adapter)
        # Local mode reads authority directly: there is no external index to update.
        for item in engine.outbox(limit=256):
            engine.acknowledge(item['id'])
        return {'backend': 'authority-only'}

    def _make_adapter(self, engine):
        if not self.adapter_factory:
            return LocalLexicalAdapter(engine)
        adapter = self.adapter_factory(engine)
        # Controllers are orchestration objects, not index/search adapters.
        # Adapt legacy host factories instead of silently losing their recall
        # and failing every outbox write with missing upsert/delete methods.
        from .adaptive_retrieval import AdaptiveRetrievalController
        if isinstance(adapter, AdaptiveRetrievalController):
            from .adaptive_memory import AdaptiveMemoryAdapter
            return AdaptiveMemoryAdapter(engine, controller=adapter)
        return adapter

    @staticmethod
    def _close_adapter(adapter):
        close = getattr(adapter, 'close', None)
        if not callable(close):
            close = getattr(getattr(adapter, 'store', None), 'close', None)
        if callable(close):
            close()

    def approve(self, key):
        """Trusted operator review, intentionally absent from model tool schemas."""
        with self.store.lock(), self.store.engine() as engine:
            with engine.db:
                cursor = engine.db.execute("UPDATE my_inbox SET status='pending',attempts=0 WHERE key=? AND status='review'", (key,))
        self._wake.set()
        return bool(cursor.rowcount)

    def retry_dead(self, key):
        with self.store.lock(), self.store.engine() as engine:
            with engine.db:
                count = engine.db.execute("UPDATE my_inbox SET status='pending',attempts=0,error='' WHERE key=? AND status='dead'", (key,)).rowcount
        self._wake.set()
        return bool(count)

    def context(self, scope, author, query, *, proactive=True, token_budget=1800):
        if not scope or not author:
            return Context('[墨渊：缺少可信身份，未读取记忆]', '', 0, 'identity-missing')
        owner, now = stable_id(scope, author), self.clock()
        # Read and receipt are serialized with writes: no stale correction can slip in.
        with self.store.lock(reuse=True), self.store.context_engine() as engine:
            self._resume_logical_erasures(engine)
            state, mood, revision, blocked = self._state(engine.db, owner)
            if blocked:
                return Context('[墨渊状态超限：有未加载的人类边界。暂停个性化追问和旧事召回，需管理员核对原文并整理台账。]', '', 0, 'state-blocked')
            adapter = self._make_adapter(engine)
            # External callbacks must see revocations committed while they run.
            local = self.adapter_factory is None and type(adapter) is LocalLexicalAdapter
            with engine.local_context_transaction() if local else engine.db:
                try:
                    guarded = ScopeAdapter(adapter, engine, owner, state['vetoes'], proactive, now=now)
                    path = ChatPath(engine, guarded, require_rerank=guarded.require_rerank,
                                    token_budget=token_budget, top_k=8, min_relevance=.15,
                                    style='archive', person_names={author: '你'}, viewer=author)
                    report = path.inject([{'role': 'user', 'content': query}], requester=owner, now=now,
                                         user_initiated=not proactive)
                finally:
                    self._close_adapter(adapter)
                items = [{'id': c['memory_id'], 'revision': c['revision']} for c in report['injected']]
                receipt = uuid.uuid4().hex
                engine.db.execute('INSERT INTO my_receipts VALUES(?,?,?,?,0)', (receipt, owner, now, encode(items)))
                engine.db.execute('DELETE FROM my_receipts WHERE at<?', (now - 86400,))
            text = render_state(state) + '\n[短期心境 · 不等于对助手的态度]\n' + encode(mood_at(mood, now)) + '\n' + report['block']
            if not report['block']:
                text += '\n[记忆召回：本轮未加载事实，不代表从未记录。' + ('检索或重排失败。' if report.get('error') or report['rerank']['status'] != 'ok' and self.adapter_factory else '') + ']'
            if not self.adapter_factory and not items:
                text += '\n[当前为本地词面召回，未启用语义模型或真实重排。]'
            pending = engine.db.execute("SELECT count(*) FROM my_inbox WHERE owner=? AND status IN ('pending','processing','review','dead')", (owner,)).fetchone()[0]
            if pending:
                text += f'\n[入库状态：另有 {pending} 条输入尚未完成整理或审核。]'
            return Context(text, receipt, len(items), 'configured-rag' if self.adapter_factory else 'local-lexical')

    def delivered(self, scope, author, receipt, transport_id):
        """Trusted transport acknowledgement ONLY; never call from sync_turn."""
        owner = stable_id(scope, author)
        if not transport_id or len(transport_id) > 512:
            raise ValueError('verified transport ID required')
        with self.store.lock(), self.store.engine() as engine:
            self._resume_logical_erasures(engine)
            row = engine.db.execute('SELECT * FROM my_receipts WHERE id=? AND owner=?', (receipt, owner)).fetchone()
            if not row or row['delivered'] or self.clock() - row['at'] > 86400:
                return False
            actions = []
            for item in json.loads(row['items']):
                current = engine.row(item['id'])
                if current and current['owner'] == owner and current['revision'] == item['revision'] and current['deleted_at'] is None and current['profile'] != 'archived':
                    actions.append(dict(item, kind='used'))
            engine.process_event(dict(id=stable_id('delivery', owner, transport_id), kind='delivery', peer_id=owner,
                                      requester_id=owner, delivered=True, content='', actions=actions), self.clock())
            with engine.db:
                engine.db.execute('UPDATE my_receipts SET delivered=1 WHERE id=?', (receipt,))
            return True

    def archive_reply(self, scope, author, event_id, text):
        with self.store.lock(), self.store.engine() as engine:
            self._resume_logical_erasures(engine)
            with engine.db:
                engine.db.execute('INSERT OR IGNORE INTO my_turns VALUES(?,?,?,?)',
                                  (stable_id(scope, author, event_id), stable_id(scope, author), self.clock(), text[:100000]))

    def status(self):
        with self.store.engine() as engine:
            return {'version': __version__, 'queue': dict(engine.db.execute('SELECT status,count(*) FROM my_inbox GROUP BY status')),
                    'erasure_pending': engine.db.execute('SELECT count(*) FROM my_erasures').fetchone()[0],
                    'blocked_states': engine.db.execute('SELECT count(*) FROM my_state WHERE blocked=1').fetchone()[0],
                    'worker_alive': bool(self._thread and self._thread.is_alive()),
                    'worker_last_error': self._worker_error,
                    'index_pending': engine.db.execute('SELECT count(*) FROM outbox WHERE ack=0').fetchone()[0],
                    'index_dead': engine.db.execute('SELECT count(*) FROM outbox WHERE ack=0 AND dead=1').fetchone()[0],
                    'retrieval': 'configured-rag' if self.adapter_factory else 'local-lexical'}

    def _erasure_backend(self):
        factory = self.adapter_factory
        if factory is None:
            return 'local'
        if factory is self._named_factory and self._backend_name:
            return 'named:' + self._backend_name
        # Anonymous host factories can retry in this instance only.
        for previous, token in self._anonymous_factories:
            if previous is factory:
                return token
        token = 'instance:' + uuid.uuid4().hex
        self._anonymous_factories.append((factory, token))
        return token

    def bind_unidentified_erasure(self, task_id):
        """Operator-only recovery after verifying the original destination.

        Bind one legacy or anonymous task to this service. Confirmed jobs and
        named destinations cannot be redirected. Regular maintenance performs
        deletion and records the actual backend response.
        """
        with self.store.lock(), self.store.engine() as engine, engine.db:
            target = self._erasure_backend()
            if target.startswith('instance:'):
                raise ValueError('recovery requires a stable erasure_backend_id')
            updated = engine.db.execute("""UPDATE my_erasures SET backend=?, error=''
                WHERE id=? AND external_done=0 AND
                (backend IS NULL OR (backend LIKE 'instance:%' AND ? != 'local'))""",
                (target, task_id, target))
            return updated.rowcount == 1

    def forget(self, scope, author):
        """Persist erasure intent first; return after logical deletion.

        Physical cleanup of busy files and configured adapters remains visible
        in status() and is retried by the worker and maintenance.
        """
        owner = stable_id(scope, author)
        with self.store.lock(), self.store.engine() as engine:
            self._resume_logical_erasures(engine)
            all_ids = [r[0] for r in engine.db.execute('SELECT id FROM memories WHERE owner=?', (owner,))]
            count = engine.db.execute('SELECT count(*) FROM memories WHERE owner=? AND purged=0', (owner,)).fetchone()[0]
            with engine.db:
                engine.db.execute('INSERT INTO my_erasures(id,owner,memory_ids,backend,inbox_rowid,events_rowid) VALUES(?,?,?,?,?,?)',
                                  (uuid.uuid4().hex, owner, encode(all_ids), self._erasure_backend(),
                                   engine.db.execute('SELECT coalesce(max(rowid),0) FROM my_inbox').fetchone()[0],
                                   engine.db.execute('SELECT coalesce(max(rowid),0) FROM events').fetchone()[0]))
                engine.db.execute("INSERT OR REPLACE INTO my_settings VALUES('compact_pending','1')")
            self._resume_logical_erasures(engine)
            self._retry_erasures(engine)
        self._wake.set()
        return count

    def _resume_logical_erasures(self, engine):
        # This phase and main_done commit atomically. Run before new intake so
        # owner-wide state removal cannot erase any post-forget state. Rowid
        # cutoffs are never reused after this phase (VACUUM can renumber rows).
        db = engine.db
        for task in db.execute('SELECT * FROM my_erasures WHERE main_done=0 ORDER BY rowid').fetchall():
            owner, ids = task['owner'], json.loads(task['memory_ids'])
            with db:
                db.execute('BEGIN IMMEDIATE')
                for mid in ids:
                    if engine.row(mid):
                        engine.erase(mid, owner, self.clock())
                db.execute("UPDATE my_inbox SET payload='',digest='',proposal=NULL,status='erased',token=NULL,error='' WHERE owner=? AND rowid<=?",
                           (owner, task['inbox_rowid']))
                db.execute("UPDATE events SET hash='' WHERE peer=? AND rowid<=?", (owner, task['events_rowid']))
                for table in ('my_state', 'my_state_history', 'my_facts', 'my_receipts', 'my_turns'):
                    db.execute(f'DELETE FROM {table} WHERE owner=?', (owner,))
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='my_adaptive_documents'").fetchone():
                    db.executemany('DELETE FROM my_adaptive_documents WHERE memory_id=?', [(mid,) for mid in ids])
                db.executemany('DELETE FROM emotion_residue WHERE memory_id=?', [(mid,) for mid in ids])
                db.execute("UPDATE my_erasures SET main_done=1,error='' WHERE id=?", (task['id'],))

    def _delete_sidecar(self, ids):
        # Open the existing database directly. Store constructors may migrate
        # schema or wait 15s for a write lock; neither belongs on forget's path.
        path = self.store.path.with_suffix('.index.db')
        if not path.is_file():
            return
        db = sqlite3.connect(str(path), timeout=.1)
        try:
            db.execute('PRAGMA secure_delete=ON')
            with db:
                db.executemany('DELETE FROM chunks WHERE memory_id=?', [(mid,) for mid in ids])
                # Triggers handle ordinary stores. Explicit cleanup also covers
                # stale FTS rows after a prior partial/index migration failure.
                for table in ('keyword_chunks', 'keyword_rowids', 'keyword_dirty'):
                    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                        db.executemany(f'DELETE FROM {table} WHERE memory_id=?', [(mid,) for mid in ids])
        finally:
            db.close()

    def _delete_external(self, engine, task, ids):
        if task['external_done']:
            return
        if task['backend'] != self._erasure_backend():
            raise RuntimeError('erasure destination requires operator or matching backend')
        if self.adapter_factory is not None:
            from .adapters.sync import _confirmed
            adapter = self._make_adapter(engine)
            try:
                for mid in ids:
                    _confirmed(adapter.delete(mid))
            finally:
                self._close_adapter(adapter)
            forget_cache = getattr(self.adapter_factory, 'forget', None)
            if callable(forget_cache):
                forget_cache(task['owner'])
        # Every target is erased and its index deletion confirmed. Do not sync
        # unrelated/new upserts or let dead-letter limits prevent erasure retry.
        with engine.db:
            engine.db.execute("UPDATE my_erasures SET external_done=1 WHERE id=?", (task['id'],))
            engine.db.executemany("""UPDATE outbox SET ack=1,last_error='' WHERE memory_id=?
                AND memory_id NOT IN (SELECT j.value FROM my_erasures t,
                json_each(t.memory_ids) j WHERE t.external_done=0)""", [(mid,) for mid in ids])

    def _retry_erasures(self, engine):
        self._resume_logical_erasures(engine)
        for task in engine.db.execute('SELECT * FROM my_erasures ORDER BY rowid').fetchall():
            ids = json.loads(task['memory_ids'])
            try:
                self._delete_sidecar(ids)
                self._delete_external(engine, task, ids)
                if not self._compact(engine):
                    continue
                with engine.db:
                    engine.db.execute('DELETE FROM my_erasures WHERE id=?', (task['id'],))
            except Exception as exc:
                with engine.db:
                    engine.db.execute('UPDATE my_erasures SET error=? WHERE id=?', (type(exc).__name__, task['id']))
        pending = engine.db.execute('SELECT count(*) FROM my_erasures').fetchone()[0]
        with engine.db:
            engine.db.execute("INSERT OR REPLACE INTO my_settings VALUES('compact_pending',?)", ('1' if pending else '0',))
        return not pending

    def _compact(self, engine):
        """FTS optimize, VACUUM and WAL truncation must all succeed."""
        targets = [(engine.db, ())]
        index = None
        pending = False
        try:
            index_path = self.store.path.with_suffix('.index.db')
            if index_path.is_file():
                index = sqlite3.connect(str(index_path), timeout=.1)
                index.execute('PRAGMA secure_delete=ON')
                targets.append((index, ('keyword_chunks',)))
            for db, fts_tables in targets:
                try:
                    compact(db, fts_tables)
                except sqlite3.OperationalError:
                    pending = True
        finally:
            if index:
                index.close()
        with engine.db:
            engine.db.execute("INSERT OR REPLACE INTO my_settings VALUES('compact_pending',?)", ('1' if pending else '0',))
        return not pending

    def maintain(self, *, force=False):
        """Daily ES maintenance; erasure retry independently every five minutes."""
        local = datetime.fromtimestamp(self.clock(), timezone(timedelta(hours=8)))
        day = local.date().isoformat()
        with self.store.lock(), self.store.engine() as engine:
            if force or self._last_erasure is None or time.monotonic() - self._last_erasure >= 300:
                if engine.db.execute('SELECT 1 FROM my_erasures LIMIT 1').fetchone():
                    self._retry_erasures(engine)
                else:
                    pending = engine.db.execute("SELECT value FROM my_settings WHERE key='compact_pending'").fetchone()
                    if pending and pending[0] == '1':
                        self._compact(engine)  # legacy 2.4.4 compaction marker
                self._last_erasure = time.monotonic()
            if not force and local.hour < 2:
                return False
            prior = engine.db.execute("SELECT value FROM my_settings WHERE key='maintenance_day'").fetchone()
            if prior and prior[0] == day and not force:
                return False
            engine.apply_plan(engine.plan(self.clock()))
            self._sync(engine)
            engine.purge(self.clock())
            with engine.db:
                engine.db.execute("INSERT OR REPLACE INTO my_settings VALUES('maintenance_day',?)", (day,))
        return True

    def drain(self, limit=1000):
        count = 0
        while count < limit and self.process_one():
            count += 1
        return count

    def sync_index(self):
        with self.store.lock(), self.store.engine() as engine:
            if engine.outbox(limit=1):
                return self._sync(engine)
        return {'pending': 0}

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        def loop():
            while not self._stop.is_set():
                try:
                    busy = self.process_one()
                    self.maintain()
                    if time.monotonic() - self._last_sync > 30:
                        self.sync_index()
                        self._last_sync = time.monotonic()
                    self._worker_error = ''
                except Exception as exc:
                    self._worker_error = type(exc).__name__
                    busy = False  # persisted queue is retained for restart/inspection
                if not busy:
                    self._wake.wait(1)
                    self._wake.clear()
        context = contextvars.copy_context()
        self._thread = threading.Thread(target=lambda: context.run(loop), daemon=True, name='moyuan-curator')
        self._thread.start()

    def shutdown(self):
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=2)
        stopped = not (self._thread and self._thread.is_alive())
        if stopped:
            self.store.close_context_engine()
            close = getattr(self.adapter_factory, 'close', None)
            if callable(close):
                close()
        return stopped
