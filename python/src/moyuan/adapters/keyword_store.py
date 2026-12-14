"""Opt-in jieba + SQLite FTS5 index over the existing vector projections.

No memory reinforcement, no cloud calls. SQL-only triggers track writes from
old and new vector-store clients alike. Readers never serve obsolete text.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from pathlib import Path

from .vector_store import SqliteVectorStore


class KeywordIndexNotReady(RuntimeError):
    pass


class JiebaTokenizer:
    def __init__(self, extra_words=()):
        try:
            import jieba
        except ImportError as exc:
            raise RuntimeError('hybrid retrieval requires jieba; install requirements-hybrid.txt') from exc
        self.words = tuple(sorted(set(extra_words)))
        if any(not isinstance(w, str) or not w.strip() for w in self.words):
            raise ValueError('extra_words must contain nonempty strings')
        self.tokenizer = jieba.Tokenizer()
        self.tokenizer.initialize()
        for word in self.words:
            self.tokenizer.add_word(unicodedata.normalize('NFKC', word).casefold())
        dictionary_hash = hashlib.sha256(Path(jieba.__file__).with_name('dict.txt').read_bytes()).hexdigest()
        self.identity = hashlib.sha256(json.dumps(
            ['jieba-search-nfkc-v1', jieba.__version__, dictionary_hash, self.words],
            ensure_ascii=False).encode()).hexdigest()

    def tokens(self, text):
        normalized = unicodedata.normalize('NFKC', str(text)).casefold()
        return [t for t in self.tokenizer.cut_for_search(normalized, HMM=False)
                if any(c.isalnum() for c in t)]


class HybridSqliteStore(SqliteVectorStore):
    def __init__(self, path, tokenizer=None):
        # Dependency failure must precede schema changes.
        self.tokenizer = tokenizer or JiebaTokenizer()
        super().__init__(path)
        try:
            self.db.executescript('''
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS keyword_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS keyword_dirty(
 job_id INTEGER PRIMARY KEY AUTOINCREMENT, memory_id TEXT NOT NULL UNIQUE);
CREATE VIRTUAL TABLE IF NOT EXISTS keyword_chunks USING fts5(
 memory_id UNINDEXED, revision UNINDEXED, chunk_index UNINDEXED,
 projection_hash UNINDEXED, tokens, tokenize='unicode61 remove_diacritics 0');
CREATE TABLE IF NOT EXISTS keyword_rowids(
 fts_rowid INTEGER PRIMARY KEY, memory_id TEXT NOT NULL, chunk_index INTEGER NOT NULL,
 UNIQUE(memory_id,chunk_index));
DROP TRIGGER IF EXISTS keyword_insert;
DROP TRIGGER IF EXISTS keyword_delete;
DROP TRIGGER IF EXISTS keyword_update;
CREATE TRIGGER keyword_insert AFTER INSERT ON chunks BEGIN
 INSERT OR REPLACE INTO keyword_dirty(memory_id) VALUES(new.memory_id);
END;
CREATE TRIGGER keyword_delete AFTER DELETE ON chunks BEGIN
 DELETE FROM keyword_chunks WHERE rowid IN
  (SELECT fts_rowid FROM keyword_rowids WHERE memory_id=old.memory_id AND chunk_index=old.chunk_index);
 DELETE FROM keyword_rowids WHERE memory_id=old.memory_id AND chunk_index=old.chunk_index;
 INSERT OR REPLACE INTO keyword_dirty(memory_id) VALUES(old.memory_id);
END;
CREATE TRIGGER keyword_update AFTER UPDATE ON chunks BEGIN
 DELETE FROM keyword_chunks WHERE rowid IN
  (SELECT fts_rowid FROM keyword_rowids WHERE memory_id=old.memory_id AND chunk_index=old.chunk_index);
 DELETE FROM keyword_rowids WHERE memory_id=old.memory_id AND chunk_index=old.chunk_index;
 INSERT OR REPLACE INTO keyword_dirty(memory_id) VALUES(old.memory_id);
 INSERT OR REPLACE INTO keyword_dirty(memory_id) VALUES(new.memory_id);
END;
''')
            row = self.db.execute("SELECT value FROM keyword_meta WHERE key='tokenizer'").fetchone()
            if row and row[0] != self.tokenizer.identity:
                raise KeywordIndexNotReady('tokenizer changed; rebuild a separate keyword index before activation')
            schema = self.db.execute("SELECT value FROM keyword_meta WHERE key='rowid_schema'").fetchone()
            if schema is None:
                # One atomic migration of existing FTS rows, without loading
                # their texts/vectors into Python or re-tokenizing them.
                self.db.execute('INSERT INTO keyword_rowids(fts_rowid,memory_id,chunk_index)'
                                ' SELECT rowid,memory_id,chunk_index FROM keyword_chunks')
                self.db.execute("INSERT INTO keyword_meta VALUES('rowid_schema','1')")
            elif schema[0] != '1':
                raise KeywordIndexNotReady('unsupported keyword rowid schema')
            if not row:
                self.db.execute("INSERT INTO keyword_meta VALUES('tokenizer',?)", (self.tokenizer.identity,))
                self.db.execute('INSERT OR IGNORE INTO keyword_dirty(memory_id) SELECT DISTINCT memory_id FROM chunks')
            self.db.commit()
        except Exception:
            self.db.rollback()
            self.close()
            raise

    def pending_keywords(self):
        return self.db.execute('SELECT COUNT(*) FROM keyword_dirty').fetchone()[0]

    def sync_keywords(self, limit=128):
        """Backfill/incrementally index a bounded batch; segment outside write lock.

        Job IDs are monotonic, so a concurrent delete/reinsert cannot pass an
        obsolete job's compare-and-swap check. A failed batch remains pending.
        """
        if type(limit) is not int or limit <= 0:
            raise ValueError('keyword sync limit must be positive')
        jobs = self.db.execute('SELECT job_id,memory_id FROM keyword_dirty ORDER BY job_id LIMIT ?', (limit,)).fetchall()
        done = 0
        for job_id, memory_id in jobs:
            rows = self.db.execute('SELECT memory_id,revision,chunk_index,projection_hash,text FROM chunks WHERE memory_id=? ORDER BY chunk_index', (memory_id,)).fetchall()
            values = [tuple(r[:4]) + (' '.join(self.tokenizer.tokens(r[4])),) for r in rows]
            # Obtain the write reservation before checking the job generation.
            with self.db:
                cur = self.db.execute('UPDATE keyword_dirty SET memory_id=memory_id WHERE job_id=? AND memory_id=?', (job_id,memory_id))
                if cur.rowcount != 1:
                    continue
                self.db.execute('DELETE FROM keyword_chunks WHERE rowid IN'
                                ' (SELECT fts_rowid FROM keyword_rowids WHERE memory_id=?)', (memory_id,))
                self.db.execute('DELETE FROM keyword_rowids WHERE memory_id=?', (memory_id,))
                for value in values:
                    inserted = self.db.execute('INSERT INTO keyword_rowids(memory_id,chunk_index) VALUES(?,?)',
                                               (value[0], value[2]))
                    self.db.execute('INSERT INTO keyword_chunks(rowid,memory_id,revision,chunk_index,projection_hash,tokens)'
                                    ' VALUES(?,?,?,?,?,?)', (inserted.lastrowid,) + value)
                self.db.execute('DELETE FROM keyword_dirty WHERE job_id=?', (job_id,))
            done += 1
        return {'processed':done, 'pending':self.pending_keywords()}

    def keyword_search(self, query, limit=10, acl_filter=None):
        if type(limit) is not int or limit < 0:
            raise ValueError('keyword search limit must be nonnegative')
        self.sync_keywords()
        if self.pending_keywords():
            raise KeywordIndexNotReady('keyword backfill pending; run sync_keywords before activation')
        tokens = list(dict.fromkeys(self.tokenizer.tokens(query)))[:64]
        if not tokens:
            return []
        # Quote every token; never interpret user's input as MATCH syntax.
        expression = ' OR '.join('"' + token.replace('"','""') + '"' for token in tokens)
        # Let FTS5 supply its native rank-ordered stream before loading any
        # projection text. Sorting a full JOIN by bm25() materializes/hydrates
        # every matching chunk even when the caller only needs a few memories.
        # Pin bm25() per query: a persisted custom rank configuration must not
        # silently change this store's score contract. Equal scores now follow
        # FTS5's native tie order, not memory_id/chunk_index lexical order.
        ranked_sql = ("SELECT rowid,rank FROM keyword_chunks WHERE keyword_chunks MATCH ?"
                      " AND rank MATCH 'bm25()' ORDER BY rank")
        hydrate_sql = '''SELECT k.rowid,c.memory_id,c.revision,c.chunk_index,c.text,c.metadata,c.projection_hash
 FROM keyword_chunks k JOIN chunks c
 ON k.memory_id=c.memory_id AND k.revision=c.revision
 AND k.chunk_index=c.chunk_index AND k.projection_hash=c.projection_hash
 WHERE k.rowid IN (%s)'''
        filters, filter_args = '', []
        acl_filter = acl_filter or {}
        owner = acl_filter.get('owner') or acl_filter.get('requester')
        if owner:
            filters += " AND (json_extract(c.metadata,'$.owner') IS NULL OR json_extract(c.metadata,'$.owner')=? OR json_extract(c.metadata,'$.visibility')='shared')"
            filter_args.append(owner)
        visibility = acl_filter.get('visibility')
        if visibility:
            filters += " AND (json_extract(c.metadata,'$.visibility') IS NULL OR json_extract(c.metadata,'$.visibility') IN (%s))" % ','.join('?' for _ in visibility)
            filter_args.extend(visibility)
        result, seen = [], set()
        batch_size = max(32, min(256, (limit or 128) * 2))
        # One read snapshot spans ranking AND hydration, including the final
        # batch after the rank cursor is exhausted. SAVEPOINT also composes
        # with a transaction already owned by the caller without committing it.
        self.db.execute('SAVEPOINT keyword_read_snapshot')
        cursor = None
        try:
            cursor = self.db.execute(ranked_sql, (expression,))
            while True:
                batch = cursor.fetchmany(batch_size)
                if not batch:
                    break
                ids = [rowid for rowid, _ in batch]
                sql = hydrate_sql % ','.join('?' for _ in ids) + filters
                hydrated = {r[0]: r for r in self.db.execute(sql, ids + filter_args)}
                for rowid, score in batch:
                    r = hydrated.get(rowid)
                    # Rejected ACL/stale/hash-mismatched rows and repeated
                    # chunks do not consume the requested distinct-memory cap.
                    if r is None or r[1] in seen:
                        continue
                    if not math.isfinite(score):
                        raise ValueError('invalid BM25 score')
                    seen.add(r[1])
                    result.append({'memory_id':r[1],'revision':r[2],'chunk_index':r[3],
                                   'text':r[4],'metadata':json.loads(r[5]),'projection_hash':r[6],
                                   'relevance':0.0,'bm25_score':-score})
                    if limit and len(result) >= limit:
                        return result
        finally:
            if cursor is not None:
                cursor.close()
            self.db.execute('RELEASE keyword_read_snapshot')
        return result
