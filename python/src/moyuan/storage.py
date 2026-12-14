"""SQLite authority store with a serialized context connection and a cross-process lock."""
from contextlib import contextmanager
from pathlib import Path
import os
import sqlite3
import threading
import time
from .scripts.memory_engine import MemoryEngine, emotion_state

RECEIPT_COLUMNS = ('id TEXT PRIMARY KEY,owner TEXT NOT NULL,at REAL NOT NULL,'
                   'items TEXT NOT NULL,delivered INTEGER NOT NULL DEFAULT 0')

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS my_inbox(
 key TEXT PRIMARY KEY, owner TEXT NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL,
 at REAL NOT NULL, status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
 lease REAL NOT NULL DEFAULT 0, token TEXT, proposal TEXT, error TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS my_inbox_pending ON my_inbox(status,lease,at);
CREATE INDEX IF NOT EXISTS my_inbox_owner ON my_inbox(owner,digest,at);
CREATE TABLE IF NOT EXISTS my_state(
 owner TEXT PRIMARY KEY, value TEXT NOT NULL, mood TEXT NOT NULL, revision INTEGER NOT NULL,
 blocked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS my_state_history(
 owner TEXT NOT NULL, revision INTEGER NOT NULL, source TEXT NOT NULL, value TEXT NOT NULL,
 PRIMARY KEY(owner,revision));
CREATE TABLE IF NOT EXISTS my_facts(
 owner TEXT NOT NULL, slot TEXT NOT NULL, memory_id TEXT NOT NULL, value TEXT NOT NULL,
 source TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
 PRIMARY KEY(owner,memory_id));
CREATE INDEX IF NOT EXISTS my_facts_current ON my_facts(owner,slot,active);
CREATE TABLE IF NOT EXISTS my_receipts({RECEIPT_COLUMNS}) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS my_turns(
 id TEXT PRIMARY KEY,owner TEXT NOT NULL,at REAL NOT NULL,assistant TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS my_settings(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS my_erasures(
 id TEXT PRIMARY KEY, owner TEXT NOT NULL, memory_ids TEXT NOT NULL,
 inbox_rowid INTEGER NOT NULL, events_rowid INTEGER NOT NULL,
 main_done INTEGER NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT '');
"""


def upgrade_receipt_layout(db):
    """Move the stock UUID-keyed ledger to one B-tree, preserving all outstanding receipts."""
    entry = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='my_receipts'").fetchone()
    if entry is None:  # SQLite may have matched a differently named/cased custom object.
        return
    sql = entry[0]
    stock = f'CREATE TABLE my_receipts({RECEIPT_COLUMNS})'
    if ''.join(sql.lower().split()) != ''.join(stock.lower().split()):
        return
    with db:
        db.execute('BEGIN IMMEDIATE')
        # Do not rebuild a custom table or invalidate other code's triggers,
        # indexes, views or foreign keys. The rowid layout stays supported.
        current = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='my_receipts'").fetchone()
        if not current or current[0] != sql:
            return
        dependent = db.execute("""SELECT 1 FROM sqlite_master WHERE name!='my_receipts'
            AND (lower(name)='my_next_receipts' OR instr(lower(sql), 'my_receipts')>0) LIMIT 1""").fetchone()
        if dependent or db.execute('SELECT 1 FROM my_receipts WHERE id IS NULL LIMIT 1').fetchone():
            return
        db.execute(f'CREATE TABLE my_next_receipts({RECEIPT_COLUMNS}) WITHOUT ROWID')
        db.execute('INSERT INTO my_next_receipts SELECT id,owner,at,items,delivered FROM my_receipts')
        db.execute('DROP TABLE my_receipts')
        db.execute('ALTER TABLE my_next_receipts RENAME TO my_receipts')


def compact(db, fts_tables=()):
    """Physically remove deleted content from one SQLite file.

    Logical deletion leaves old bytes in free pages, in old WAL frames and in
    FTS5 index segments. This merges the FTS segments, rebuilds the file and
    truncates the WAL. Raises sqlite3.OperationalError if another connection
    keeps the database busy.
    """
    if db.in_transaction:
        db.commit()
    previous_timeout = db.execute('PRAGMA busy_timeout').fetchone()[0]
    db.execute('PRAGMA busy_timeout=1000')  # a busy file is retried later, not waited on
    try:
        for table in fts_tables:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                db.execute(f"INSERT INTO {table}({table}) VALUES('optimize')")
                db.commit()
        db.execute('VACUUM')
        busy = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0]
        if busy:
            # A reader still holds old WAL frames; they would stay on disk.
            raise sqlite3.OperationalError('WAL checkpoint blocked by another connection')
    finally:
        db.execute(f'PRAGMA busy_timeout={int(previous_timeout)}')


class ServiceEngine(MemoryEngine):
    _local_rows = None

    @contextmanager
    def local_context_transaction(self):
        """Pin authority rows through the built-in lexical read and its receipt commit."""
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self._local_rows = {}
            self._local_emotions = {}
            self._local_read_changes = self.db.total_changes
            try:
                yield
            finally:
                self._local_rows = None
                self._local_emotions = None

    def _injection_emotion(self, row):
        if self._local_rows is None:
            return emotion_state(row)
        # Only parsed inputs are reused, within the locked snapshot. The gate
        # still evaluates the current row, request type, time and thresholds.
        raw = row.get('emotion') or ''
        if raw not in self._local_emotions:
            self._local_emotions[raw] = emotion_state(row)
        return self._local_emotions[raw]

    def row(self, mid):
        rows = self._local_rows
        # A write on this same connection would be visible inside the snapshot.
        # Fall back to fresh rows for the remainder of such a request.
        if rows is not None and (not self.db.in_transaction or self.db.total_changes != self._local_read_changes):
            self._local_rows = rows = None
        if rows is None:
            return super().row(mid)
        if mid not in rows:
            rows[mid] = super().row(mid)
        row = rows[mid]
        return row.copy() if row is not None else None

    # The erasure worker owns these deletes until their destination confirms.
    # Filter before LIMIT so unrelated indexing continues during an outage.
    pending_outbox_sql = """SELECT * FROM outbox WHERE ack=0 AND dead=0
        AND memory_id NOT IN (SELECT j.value FROM my_erasures t,
        json_each(t.memory_ids) j WHERE t.external_done=0) ORDER BY id"""


class Store:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self._pid = os.getpid()
        self._context_guard = threading.Lock()
        self._cached_engine = None
        self._context_file_guard = threading.Lock()
        self._context_file = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock(), self.engine() as engine:
            engine.db.executescript(SCHEMA)
            upgrade_receipt_layout(engine.db)
            # Create this only after the rowid upgrade. An earlier index would
            # look like a user dependency and block migration of the old table.
            # SQLite quotes the table name after the migration's ALTER TABLE.
            schema = engine.db.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='my_receipts'"
            ).fetchone()
            expected = f'CREATE TABLE my_receipts({RECEIPT_COLUMNS}) WITHOUT ROWID'
            if schema and schema[0].replace('"my_receipts"', 'my_receipts') == expected:
                engine.db.execute('CREATE INDEX IF NOT EXISTS my_receipts_at ON my_receipts(at)')
            # 2.4.3: model-written input is journaled apart from human evidence.
            columns = {row[1] for row in engine.db.execute('PRAGMA table_info(my_inbox)')}
            if 'origin' not in columns:
                with engine.db:
                    engine.db.execute("ALTER TABLE my_inbox ADD COLUMN origin TEXT NOT NULL DEFAULT 'human'")

            fields = {row[1] for row in engine.db.execute('PRAGMA table_info(my_erasures)')}
            with engine.db:
                if 'backend' not in fields:
                    engine.db.execute("ALTER TABLE my_erasures ADD COLUMN backend TEXT")
                if 'external_done' not in fields:
                    engine.db.execute("ALTER TABLE my_erasures ADD COLUMN external_done INTEGER NOT NULL DEFAULT 0")

    def _open_engine(self, *, check_same_thread=True):
        engine = ServiceEngine(str(self.path), check_same_thread=check_same_thread)
        try:
            engine.db.execute('PRAGMA synchronous=FULL')
            # Deleted or overwritten content is zeroed, not left in free pages.
            engine.db.execute('PRAGMA secure_delete=ON')
        except BaseException:
            engine.close()
            raise
        return engine

    @contextmanager
    def engine(self):
        engine = self._open_engine()
        try:
            yield engine
        finally:
            engine.close()

    @contextmanager
    def context_engine(self):
        """Borrow for one request under Store.lock(); shutdown may run on another thread."""
        if os.getpid() != self._pid:
            # A pre-fork service must not borrow the parent's connection or mutex.
            with self.engine() as engine:
                yield engine
            return
        with self._context_guard:
            if self._cached_engine is None:
                self._cached_engine = self._open_engine(check_same_thread=False)
            engine = self._cached_engine
            try:
                yield engine
                # Match the rollback-on-close behavior of the one-shot engine.
                if engine.db.in_transaction:
                    engine.db.rollback()
            except BaseException:
                self._cached_engine = None
                engine.close()
                raise

    def close_context_engine(self):
        if os.getpid() == self._pid:
            with self._context_file_guard:
                if self._context_file is not None:
                    self._context_file.close()
                    self._context_file = None
            with self._context_guard:
                if self._cached_engine is not None:
                    self._cached_engine.close()
                    self._cached_engine = None

    @contextmanager
    def _lock_stream(self, reuse):
        # Windows pins the lock-file name while a handle is open. POSIX permits
        # unlinking an open inode, so always open the current path there.
        if not reuse or os.name != 'nt' or os.getpid() != self._pid or not self._context_file_guard.acquire(False):
            with open(str(self.path) + '.lock', 'a+b') as stream:
                yield stream
            return
        try:
            if self._context_file is None:
                self._context_file = open(str(self.path) + '.lock', 'a+b')
            yield self._context_file
        except BaseException:
            if self._context_file is not None:
                self._context_file.close()
                self._context_file = None
            raise
        finally:
            self._context_file_guard.release()

    @contextmanager
    def lock(self, *, reuse=False):
        with self._lock_stream(reuse) as stream:
            stream.seek(0, 2)
            if not stream.tell():
                stream.write(b'0')
                stream.flush()
            deadline = time.monotonic() + 15
            while True:
                try:
                    stream.seek(0)
                    if os.name == 'nt':
                        import msvcrt
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Moyuan writer lock busy')
                    time.sleep(.02)
            try:
                yield
            finally:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_UN)
