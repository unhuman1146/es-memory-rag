"""Compatibility of the receipt layout and parity of the local CPU optimizations."""
import json
import math
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from moyuan import HumanMessage, MemoryService
from moyuan.adapters.chat_path import estimate_tokens
from moyuan.adapters.embedding import tokenize
from moyuan.retrieval import LocalLexicalAdapter
from moyuan.storage import upgrade_receipt_layout

ROOT = Path(__file__).resolve().parents[1]
NOW = 1780000000
LEGACY = """CREATE TABLE my_receipts(
 id TEXT PRIMARY KEY,owner TEXT NOT NULL,at REAL NOT NULL,items TEXT NOT NULL,delivered INTEGER NOT NULL DEFAULT 0)"""


class ReceiptSchemaTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.execute(LEGACY)
        self.db.executemany('INSERT INTO my_receipts VALUES(?,?,?,?,?)',
                            [('seen','a',100,'[]',1), ('ready','b',200,'[{"revision":2}]',0)])
        self.db.commit()

    def rows(self):
        return self.db.execute('SELECT * FROM my_receipts ORDER BY id').fetchall()

    def schema(self):
        return self.db.execute("SELECT sql FROM sqlite_master WHERE name='my_receipts'").fetchone()[0]

    def test_preserves_existing_receipts_and_is_idempotent(self):
        before = self.rows()
        upgrade_receipt_layout(self.db)
        self.assertIn('WITHOUT ROWID', self.schema())
        self.assertEqual(self.rows(), before)
        version = self.db.execute('PRAGMA schema_version').fetchone()
        upgrade_receipt_layout(self.db)
        self.assertEqual(self.db.execute('PRAGMA schema_version').fetchone(), version)

    def test_failure_after_copy_rolls_back_schema_and_data(self):
        before, schema = self.rows(), self.schema()
        self.db.set_authorizer(lambda action,*args: sqlite3.SQLITE_DENY if action==sqlite3.SQLITE_ALTER_TABLE else sqlite3.SQLITE_OK)
        with self.assertRaises(sqlite3.DatabaseError):
            upgrade_receipt_layout(self.db)
        self.db.set_authorizer(None)
        self.assertFalse(self.db.in_transaction)
        self.assertEqual(self.schema(),schema)
        self.assertEqual(self.rows(),before)
        self.assertIsNone(self.db.execute("SELECT 1 FROM sqlite_master WHERE name='my_next_receipts'").fetchone())
        upgrade_receipt_layout(self.db)
        self.assertEqual(self.rows(),before)

    def test_custom_dependencies_and_nullable_legacy_ids_stay_usable(self):
        schema = self.schema()
        for ddl, cleanup in [
                ('CREATE INDEX custom_at ON my_receipts(at)', 'DROP INDEX custom_at'),
                ('CREATE VIEW ledger AS SELECT rowid FROM my_receipts','DROP VIEW ledger'),
                ('CREATE TABLE child(id TEXT REFERENCES my_receipts(id))', 'DROP TABLE child'),
                ('CREATE TRIGGER guard BEFORE DELETE ON my_receipts BEGIN SELECT 1; END', 'DROP TRIGGER guard'),
                ('CREATE TABLE my_next_receipts(c)', 'DROP TABLE my_next_receipts')]:
            self.db.execute(ddl)
            upgrade_receipt_layout(self.db)
            self.assertEqual(self.schema(),schema)
            self.db.execute(cleanup)
        with self.db:
            self.db.execute("INSERT INTO my_receipts VALUES(NULL,'x',12,'[]',0)")
        upgrade_receipt_layout(self.db)
        self.assertEqual(self.schema(),schema)
        self.assertEqual(len(self.rows()),3)

    def test_custom_case_keeps_the_original_table_name_and_data(self):
        initial = self.rows()
        self.db.execute('ALTER TABLE my_receipts RENAME TO rename_in_fixture')
        self.db.execute('ALTER TABLE rename_in_fixture RENAME TO MY_RECEIPTS')
        upgrade_receipt_layout(self.db)
        row = self.db.execute("SELECT sql FROM sqlite_master WHERE name='MY_RECEIPTS'").fetchone()
        self.assertIsNotNone(row)
        self.assertNotIn('WITHOUT ROWID',row[0])
        self.assertEqual(self.rows(),initial)


class RetrievalTests(unittest.TestCase):
    def test_overlap_matches_reference_tokenizer_for_chinese_and_mixed_scripts(self):
        with closing(sqlite3.connect(':memory:')) as db:
            db.row_factory = sqlite3.Row
            db.execute('CREATE TABLE memories(id,owner,visibility,deleted_at,purged,profile,revision,text,weight,source_ids)')
            texts = ('泉州和泉港','泉ABC_123州','alpha州Ως','一二三四五六七八九十','周末去了𠮷野家','龥泉龥','ALPHA 泉州')
            for i,text in enumerate(texts):
                db.execute("INSERT INTO memories VALUES(?,'u','private',NULL,0,'fact',1,?,10,'[]')",(str(i),text))
            db.execute("INSERT INTO memories VALUES('other','v','private',NULL,0,'fact',1,'泉州',10,'[]')")
            adapter = LocalLexicalAdapter(SimpleNamespace(db=db))
            for query in ('泉州','州州泉','一二三四五六七八','一二三四五六七八九','泉ABC','alpha','123','ΩΣ','𠮷龥','龥泉','...'):
                tokens = set(tokenize(query))
                expected = [(str(i), len(tokens & set(tokenize(t))) / len(tokens)) for i,t in enumerate(texts)] if tokens else []
                expected = sorted((p for p in expected if p[1]>=.15),key=lambda p:(-p[1],p[0]))
                for limit in (0,2,10):
                    actual = adapter.search(query,{'requester':'u'},limit)
                    self.assertEqual([(r['memory_id'],r['score']) for r in actual],expected[:limit] if limit else expected)

    def test_render_token_budget_exact_for_all_character_widths(self):
        for s in ('','a','12345','中文👩‍🔬','A\x7f\x80_é','\ud800z','四aé2'*80,['A','中']):
            wide = sum(ord(ch)>127 for ch in s)
            self.assertEqual(estimate_tokens(s),wide+math.ceil((len(s)-wide)/4))

    def test_cached_emotion_input_rechecks_time_request_type_and_writes(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.agent-tmp') as root:
            service = MemoryService(Path(root)/'e.db',clock=lambda:NOW)
            try:
                service.ingest(HumanMessage('m','s','u','我住在泉州。',NOW-1))
                service.drain()
                with service.store.lock(), service.store.context_engine() as engine:
                    db = engine.db
                    mid = db.execute('SELECT id FROM memories').fetchone()[0]
                    with db:
                        db.execute('UPDATE memories SET emotion=? WHERE id=?',(json.dumps({
                            'snapshot':{'valence':-1,'strength':1},'affect':{'charge':1,'updated_at':NOW}}),mid))
                    with engine.local_context_transaction():
                        self.assertFalse(engine.injection_allowed(mid, NOW, False))
                        self.assertTrue(engine.injection_allowed(mid, NOW, True))
                        self.assertTrue(engine.injection_allowed(mid, NOW+86400*1000, False))
                        db.execute('UPDATE memories SET emotion=? WHERE id=?',(json.dumps({'sensitive':True}),mid))
                        self.assertFalse(engine.injection_allowed(mid, NOW+86400*1000, False))
                        db.execute('UPDATE memories SET deleted_at=? WHERE id=?',(NOW,mid))
                        self.assertFalse(engine.injection_allowed(mid, NOW, True))
            finally:
                service.shutdown()


if __name__ == '__main__':
    unittest.main(verbosity=2)
