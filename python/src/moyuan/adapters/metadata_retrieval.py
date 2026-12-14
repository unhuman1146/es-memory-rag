"""Optional host-authored recall directory, not semantic relevance or authority.

API: directory = MetadataRetrieval(store.db); directory.sync_pending(limit=128)
     directory.search(RecallHints(persons=('qq:123',), themes=('travel',)), limit=45)

Host projections may supply recall_persons/recall_themes (stable, exact string
IDs), event_time (UTC Unix seconds), and weight. Nothing is inferred from text,
nicknames, created_at, or decay timestamps. OR within each list, AND between
dimensions; time/weight bounds are inclusive. Empty hints retrieve nothing.

This opt-in sidecar lives in the chunks database so SQL-only triggers invalidate
old writers too. Missing/invalid metadata contributes no candidates. Queries
never synchronize the durable queue: the host schedules bounded sync_pending()
work. Dirty rows are absent rather than served stale. rebuild() is explicit.
Malformed projections are counted as rejected_chunks and acknowledged; correcting
their chunk metadata enqueues them again. They cannot stall the other branches.

Search streams ordered directory entries, validates current chunk identities
through a covering index, and reads text only for selected distinct memories.
It never reads vectors. Its read snapshot
is not an authorization decision: callers MUST apply the authoritative engine
ACL/revision checks and real reranking, with apply_relevance_floor=False for this
branch. relevance=0.0 is a placeholder, NOT a passing relevance score. Weight
sorting does not qualify an item for injection. No engine/ESDM writes occur.
Tradeoffs: each dimension uses exact IDs (no aliases or fuzzy time parsing); the
SQL planner may scan/sort matching directory entries, but only the bounded chosen
bodies enter Python. Initial bootstrap/rebuild and sync are worker operations,
not foreground query work. One representative matching chunk per memory is
returned; the caller can expand other chunks after authoritative checks.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass


def _labels(value, field):
    if not isinstance(value, (tuple, list)) or len(value) > 64 or any(
            not isinstance(x, str) or not x.strip() or len(x) > 256 for x in value):
        raise ValueError(field + ' must contain at most 64 explicit nonempty IDs')
    return tuple(dict.fromkeys(value))


def _finite(value, field, nonnegative=False):
    if value is None:
        return None
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid or (nonnegative and value < 0):
        raise ValueError(field + ' must be a finite number or None')
    return float(value)


@dataclass(frozen=True)
class RecallHints:
    persons: tuple[str, ...] = ()
    themes: tuple[str, ...] = ()
    event_time_from: float | None = None
    event_time_to: float | None = None
    weight_min: float | None = None
    weight_max: float | None = None

    def __post_init__(self):
        object.__setattr__(self, 'persons', _labels(self.persons, 'persons'))
        object.__setattr__(self, 'themes', _labels(self.themes, 'themes'))
        for field in ('event_time_from', 'event_time_to', 'weight_min', 'weight_max'):
            object.__setattr__(self, field, _finite(getattr(self, field), field, field.startswith('weight_')))
        for lower, upper in ((self.event_time_from, self.event_time_to), (self.weight_min, self.weight_max)):
            if lower is not None and upper is not None and lower > upper:
                raise ValueError('recall range is reversed')

    @property
    def empty(self):
        return not self.persons and not self.themes and all(x is None for x in (
            self.event_time_from, self.event_time_to, self.weight_min, self.weight_max))


class MetadataRetrieval:
    """Borrow an existing SQLite chunks connection; never close it.

    Construction/sync/rebuild require no caller-owned transaction, because they
    commit sidecar maintenance. Search preserves caller transactions. Initialization
    enqueues existing chunks once, without reading their bodies or vectors.
    """
    def __init__(self, db):
        if not isinstance(db, sqlite3.Connection):
            raise ValueError('metadata retrieval requires the chunks SQLite connection')
        self.db = db
        self._worker_transaction_check()
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone():
            raise ValueError('initialize the chunk store before its recall directory')
        try:
            db.executescript('''
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS recall_schema(version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS recall_dirty(
 job_id INTEGER PRIMARY KEY AUTOINCREMENT, memory_id TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS recall_catalog(
 memory_id TEXT NOT NULL, chunk_index INTEGER NOT NULL, revision INTEGER NOT NULL,
 projection_hash TEXT NOT NULL, event_time REAL, weight REAL,
 visibility TEXT NOT NULL, owner TEXT,
 PRIMARY KEY(memory_id,chunk_index));
CREATE INDEX IF NOT EXISTS recall_by_time ON recall_catalog(event_time,memory_id,chunk_index);
CREATE INDEX IF NOT EXISTS recall_by_weight ON recall_catalog(weight,memory_id,chunk_index);
-- Equality weight queries can stream their time/memory order without a sort.
-- Keep identity/ACL columns in the directory index, never chunk payloads.
CREATE INDEX IF NOT EXISTS recall_weight_time ON recall_catalog(
 weight,event_time DESC,memory_id,chunk_index,revision,projection_hash,visibility,owner);
-- Existence checks must not visit the chunks table's text/vector pages.
CREATE INDEX IF NOT EXISTS recall_chunk_identity ON chunks(
 memory_id,chunk_index,revision,projection_hash);
CREATE TABLE IF NOT EXISTS recall_persons(
 person TEXT NOT NULL, memory_id TEXT NOT NULL, chunk_index INTEGER NOT NULL,
 PRIMARY KEY(person,memory_id,chunk_index));
CREATE INDEX IF NOT EXISTS recall_person_memory ON recall_persons(memory_id,chunk_index);
CREATE TABLE IF NOT EXISTS recall_themes(
 theme TEXT NOT NULL, memory_id TEXT NOT NULL, chunk_index INTEGER NOT NULL,
 PRIMARY KEY(theme,memory_id,chunk_index));
CREATE INDEX IF NOT EXISTS recall_theme_memory ON recall_themes(memory_id,chunk_index);
CREATE TRIGGER IF NOT EXISTS recall_insert AFTER INSERT ON chunks BEGIN
 DELETE FROM recall_catalog WHERE memory_id=new.memory_id;
 DELETE FROM recall_persons WHERE memory_id=new.memory_id;
 DELETE FROM recall_themes WHERE memory_id=new.memory_id;
 INSERT OR REPLACE INTO recall_dirty(memory_id) VALUES(new.memory_id);
END;
CREATE TRIGGER IF NOT EXISTS recall_delete AFTER DELETE ON chunks BEGIN
 DELETE FROM recall_catalog WHERE memory_id=old.memory_id;
 DELETE FROM recall_persons WHERE memory_id=old.memory_id;
 DELETE FROM recall_themes WHERE memory_id=old.memory_id;
 INSERT OR REPLACE INTO recall_dirty(memory_id) VALUES(old.memory_id);
END;
CREATE TRIGGER IF NOT EXISTS recall_update AFTER UPDATE ON chunks BEGIN
 DELETE FROM recall_catalog WHERE memory_id IN (old.memory_id,new.memory_id);
 DELETE FROM recall_persons WHERE memory_id IN (old.memory_id,new.memory_id);
 DELETE FROM recall_themes WHERE memory_id IN (old.memory_id,new.memory_id);
 INSERT OR REPLACE INTO recall_dirty(memory_id) VALUES(old.memory_id);
 INSERT OR REPLACE INTO recall_dirty(memory_id) VALUES(new.memory_id);
END;
''')
            versions = db.execute('SELECT version FROM recall_schema').fetchall()
            if not versions:
                db.execute('INSERT INTO recall_schema VALUES(1)')
                db.execute('INSERT OR IGNORE INTO recall_dirty(memory_id) SELECT DISTINCT memory_id FROM chunks')
            elif len(versions) != 1 or versions[0][0] != 1:
                raise ValueError('unsupported recall directory schema')
            db.commit()
        except Exception:
            db.rollback()
            raise

    def _worker_transaction_check(self):
        if self.db.in_transaction:
            raise ValueError('recall maintenance cannot commit a caller-owned transaction')

    def pending(self):
        return self.db.execute('SELECT COUNT(*) FROM recall_dirty').fetchone()[0]

    def rebuild(self):
        """Invalidate all directory rows and enqueue current chunks atomically."""
        self._worker_transaction_check()
        with self.db:
            for table in ('recall_persons', 'recall_themes', 'recall_catalog', 'recall_dirty'):
                self.db.execute('DELETE FROM ' + table)
            self.db.execute('INSERT INTO recall_dirty(memory_id) SELECT DISTINCT memory_id FROM chunks')
        return self.pending()

    @staticmethod
    def _projection(raw):
        meta = json.loads(raw)
        if not isinstance(meta, dict):
            raise ValueError('metadata is not an object')
        persons = _labels(meta.get('recall_persons', ()), 'recall_persons')
        themes = _labels(meta.get('recall_themes', ()), 'recall_themes')
        when = _finite(meta.get('event_time'), 'event_time')
        weight = _finite(meta.get('weight'), 'weight', True)
        identity = meta.get('_embedding_identity')
        if (not isinstance(identity, dict) or set(identity) != {'provider', 'model', 'version', 'dim'}
                or type(identity['dim']) is not int or identity['dim'] <= 0
                or any(not isinstance(identity[x], str) or not identity[x] for x in ('provider', 'model', 'version'))):
            raise ValueError('projection requires its embedding identity')
        visibility, owner = meta.get('visibility'), meta.get('owner')
        if visibility not in ('shared', 'private') or (owner is not None and not isinstance(owner, str)):
            raise ValueError('projection requires explicit visibility and owner type')
        if not persons and not themes and when is None and weight is None:
            return None
        return persons, themes, when, weight, visibility, owner

    def _sync_job(self, job_id, memory_id):
        # The no-op UPDATE acquires the write reservation before reading chunks.
        # A replaced generation cannot acknowledge or overwrite newer work.
        with self.db:
            cur = self.db.execute('UPDATE recall_dirty SET memory_id=memory_id WHERE job_id=? AND memory_id=?',
                                  (job_id, memory_id))
            if cur.rowcount != 1:
                return False, 0
            rows = self.db.execute('SELECT revision,chunk_index,projection_hash,metadata FROM chunks '
                                   'WHERE memory_id=? ORDER BY chunk_index', (memory_id,)).fetchall()
            for table in ('recall_persons', 'recall_themes', 'recall_catalog'):
                self.db.execute('DELETE FROM ' + table + ' WHERE memory_id=?', (memory_id,))
            rejected = 0
            for revision, chunk, digest, raw in rows:
                try:
                    projection = self._projection(raw)
                    if type(revision) is not int or revision < 1 or not digest:
                        raise ValueError('missing projection revision/hash')
                except (ValueError, TypeError, OverflowError):
                    rejected += 1
                    continue
                if projection is None:
                    continue
                persons, themes, when, weight, visibility, owner = projection
                self.db.execute('INSERT INTO recall_catalog VALUES(?,?,?,?,?,?,?,?)',
                                (memory_id, chunk, revision, digest, when, weight, visibility, owner))
                self.db.executemany('INSERT INTO recall_persons VALUES(?,?,?)',
                                    [(person, memory_id, chunk) for person in persons])
                self.db.executemany('INSERT INTO recall_themes VALUES(?,?,?)',
                                    [(theme, memory_id, chunk) for theme in themes])
            self.db.execute('DELETE FROM recall_dirty WHERE job_id=?', (job_id,))
        return True, rejected

    def sync_pending(self, limit=128):
        self._worker_transaction_check()
        if type(limit) is not int or not 1 <= limit <= 4096:
            raise ValueError('sync limit must be in 1..4096')
        jobs = self.db.execute('SELECT job_id,memory_id FROM recall_dirty ORDER BY job_id LIMIT ?', (limit,)).fetchall()
        processed = rejected = 0
        for job_id, memory_id in jobs:
            done, invalid = self._sync_job(job_id, memory_id)
            processed += done
            rejected += invalid
        return {'processed': processed, 'rejected_chunks': rejected, 'pending': self.pending()}

    def search(self, hints, limit=45, acl_filter=None, order_by='event_time'):
        """Bounded candidate directory; unknown times/weights never become zero.

        This is an index ACL prefilter, not an authoritative permission check.
        A scope filter must be applied by the host's authority layer too.
        """
        if not isinstance(hints, RecallHints):
            raise ValueError('explicit RecallHints required')
        if type(limit) is not int or not 0 <= limit <= 4096:
            raise ValueError('metadata candidate limit must be in 0..4096; zero disables the branch')
        if order_by not in ('event_time', 'weight'):
            raise ValueError('unsupported directory order')
        if hints.empty or limit == 0:
            return []
        clauses, args = [], []
        for labels, table, column in ((hints.persons, 'recall_persons', 'person'),
                                      (hints.themes, 'recall_themes', 'theme')):
            if labels:
                clauses.append('(d.memory_id,d.chunk_index) IN (SELECT memory_id,chunk_index FROM '
                               + table + ' WHERE ' + column + ' IN (' + ','.join('?' * len(labels)) + '))')
                args.extend(labels)
        weight_equal = hints.weight_min is not None and hints.weight_min == hints.weight_max
        for column, lower, upper in (('event_time', hints.event_time_from, hints.event_time_to),
                                      ('weight', hints.weight_min, hints.weight_max)):
            # Besides preserving inclusive semantics, equality exposes the
            # leading constant of recall_weight_time to the SQLite planner.
            if lower is not None and lower == upper:
                clauses.append('d.' + column + '=?')
                args.append(lower)
            else:
                if lower is not None:
                    clauses.append('d.' + column + '>=?')
                    args.append(lower)
                if upper is not None:
                    clauses.append('d.' + column + '<=?')
                    args.append(upper)
        acl_filter = acl_filter or {}
        requester = acl_filter.get('requester') or acl_filter.get('owner')
        clauses.append("(d.visibility='shared' OR (? IS NOT NULL AND ?<>'' AND d.owner=?))")
        args.extend((requester, requester, requester))
        visibility = acl_filter.get('visibility')
        if visibility is not None:
            if not isinstance(visibility, (list, tuple)) or any(v not in ('shared', 'private') for v in visibility):
                raise ValueError('visibility filter must be an explicit sequence')
            if not visibility:
                return []
            clauses.append('d.visibility IN (' + ','.join('?' * len(visibility)) + ')')
            args.extend(visibility)
        current = ('EXISTS (SELECT 1 FROM chunks c INDEXED BY recall_chunk_identity '
                   'WHERE c.memory_id=d.memory_id AND c.chunk_index=d.chunk_index '
                   'AND c.revision=d.revision AND c.projection_hash=d.projection_hash)')
        predicates = ' AND '.join(clauses) + ' AND ' + current
        # The first valid matching chunk encountered for a memory has its
        # greatest matching order value (NULLs last), exactly like MAX/GROUP
        # BY. Ties between memories retain ascending memory_id. The chosen
        # representative is determined separately: it need not be this chunk.
        ordered_index = (' INDEXED BY recall_weight_time'
                         if order_by == 'event_time' and weight_equal
                         and not hints.persons and not hints.themes else '')
        sql = ('SELECT d.memory_id FROM recall_catalog d' + ordered_index + ' WHERE '
               + predicates + ' ORDER BY d.' + order_by + ' DESC,d.memory_id,d.chunk_index')
        representative_sql = ('SELECT d.chunk_index FROM recall_catalog d WHERE d.memory_id=? AND '
                              + predicates + ' ORDER BY d.chunk_index LIMIT 1')
        self.db.execute('SAVEPOINT recall_read_snapshot')
        try:
            cursor = self.db.execute(sql, args)
            results, seen = [], set()
            try:
                for (memory_id,) in cursor:
                    if memory_id in seen:
                        continue
                    seen.add(memory_id)
                    representative = self.db.execute(representative_sql, [memory_id] + args).fetchone()
                    if representative is None:
                        continue
                    row = self.db.execute('SELECT c.memory_id,c.revision,c.chunk_index,c.text,c.metadata,c.projection_hash '
                        'FROM chunks c JOIN recall_catalog d ON c.memory_id=d.memory_id AND c.chunk_index=d.chunk_index '
                        'AND c.revision=d.revision AND c.projection_hash=d.projection_hash '
                        'WHERE c.memory_id=? AND c.chunk_index=?', (memory_id, representative[0])).fetchone()
                    if row is not None:
                        results.append({'memory_id': row[0], 'revision': row[1], 'chunk_index': row[2],
                                        'text': row[3], 'metadata': json.loads(row[4]), 'projection_hash': row[5],
                                        'relevance': 0.0, 'metadata_match': True})
                        if len(results) >= limit:
                            break
            finally:
                cursor.close()
            return results
        finally:
            self.db.execute('RELEASE SAVEPOINT recall_read_snapshot')
