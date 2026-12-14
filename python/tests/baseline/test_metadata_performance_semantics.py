"""Small directory equivalence/plan tests; the oracle is the pre-optimization SQL.

Run after dot-sourcing E:\\MoyuanLab\\env.ps1. No scale benchmarks or model calls.
"""
import json
import sqlite3
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adapters.metadata_retrieval import MetadataRetrieval, RecallHints
from adapters.vector_store import SqliteVectorStore

IDENTITY = {'provider':'directory-oracle','model':'tiny','version':'1','dim':2}


def old_sql_reference(db, hints, limit=45, acl_filter=None, order_by='event_time'):
    """Original JOIN/GROUP/MAX/MIN query, independently retained as the oracle."""
    if hints.empty or limit == 0:
        return []
    clauses, args = [], []
    for labels, table, column in ((hints.persons,'recall_persons','person'),
                                  (hints.themes,'recall_themes','theme')):
        if labels:
            clauses.append('(d.memory_id,d.chunk_index) IN (SELECT memory_id,chunk_index FROM '
                           +table+' WHERE '+column+' IN ('+','.join('?'*len(labels))+'))')
            args.extend(labels)
    for column, op, value in (('event_time','>=',hints.event_time_from),('event_time','<=',hints.event_time_to),
                              ('weight','>=',hints.weight_min),('weight','<=',hints.weight_max)):
        if value is not None:
            clauses.append('d.'+column+op+'?')
            args.append(value)
    acl = acl_filter or {}
    requester = acl.get('requester') or acl.get('owner')
    clauses.append("(d.visibility='shared' OR (? IS NOT NULL AND ?<>'' AND d.owner=?))")
    args.extend((requester,requester,requester))
    visibility = acl.get('visibility')
    if visibility is not None:
        if not visibility:
            return []
        clauses.append('d.visibility IN ('+','.join('?'*len(visibility))+')')
        args.extend(visibility)
    sql = ('SELECT d.memory_id,MIN(d.chunk_index),MAX(d.'+order_by+') AS directory_order '
           'FROM recall_catalog d JOIN chunks c ON c.memory_id=d.memory_id AND c.chunk_index=d.chunk_index '
           'AND c.revision=d.revision AND c.projection_hash=d.projection_hash WHERE '
           +' AND '.join(clauses)+' GROUP BY d.memory_id ORDER BY directory_order DESC,d.memory_id LIMIT ?')
    db.execute('SAVEPOINT old_directory_reference')
    try:
        selected = db.execute(sql,args+[limit]).fetchall()
        result = []
        for mid, chunk, _ in selected:
            row = db.execute('SELECT c.memory_id,c.revision,c.chunk_index,c.text,c.metadata,c.projection_hash '
                'FROM chunks c JOIN recall_catalog d ON c.memory_id=d.memory_id AND c.chunk_index=d.chunk_index '
                'AND c.revision=d.revision AND c.projection_hash=d.projection_hash '
                'WHERE c.memory_id=? AND c.chunk_index=?',(mid,chunk)).fetchone()
            if row is not None:
                result.append({'memory_id':row[0],'revision':row[1],'chunk_index':row[2],
                    'text':row[3],'metadata':json.loads(row[4]),'projection_hash':row[5],
                    'relevance':0.0,'metadata_match':True})
        return result
    finally:
        db.execute('RELEASE SAVEPOINT old_directory_reference')


class MetadataQueryEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='metadata-query-oracle-')
        self.path = Path(self.tmp.name)/'chunks.db'
        self.store = SqliteVectorStore(self.path)
        self.writer = SqliteVectorStore(self.path)
        self.directory = MetadataRetrieval(self.store.db)

    def tearDown(self):
        self.writer.close()
        self.store.close()
        self.tmp.cleanup()

    def put(self, mid, chunks, body_size=0):
        with self.writer.db:
            self.writer.db.execute('DELETE FROM chunks WHERE memory_id=?',(mid,))
            for i, changes in enumerate(chunks):
                meta = {'recall_persons':['a'],'recall_themes':['travel'],
                        'event_time':None,'weight':50.,'visibility':'shared','owner':'reader',
                        '_embedding_identity':IDENTITY}
                meta.update(changes)
                self.writer.db.execute('INSERT INTO chunks(memory_id,revision,chunk_index,text,vector,dim,metadata,projection_hash) '
                    'VALUES(?,1,?,?,?,2,?,?)',(mid,i,mid+':'+str(i)+'x'*body_size,array('f',[1.,0.]).tobytes(),
                                             json.dumps(meta),mid+'-hash'))

    def sync(self):
        while self.directory.pending():
            self.directory.sync_pending()

    def fixture(self):
        self.put('repr',[{'event_time':1},{'event_time':400}])
        self.put('rival',[{'event_time':200}])
        self.put('stale-high',[{'event_time':900},{'event_time':100}])
        self.put('alpha',[{'event_time':1,'weight':7,'recall_persons':['a','b'],'recall_themes':['work']},
                          {'event_time':9},
                          {'event_time':9,'weight':80,'visibility':'private','owner':'other'},
                          {'recall_persons':['b']}])
        self.put('beta',[{'event_time':9,'recall_persons':['b']},
                         {'event_time':3,'weight':1,'recall_themes':['work']}])
        self.put('gamma',[{'weight':None},
                          {'event_time':2,'visibility':'private'}])
        self.put('split',[{'recall_themes':['foo']},{'recall_persons':['c']}])
        self.put('zero',[{'event_time':0,'weight':0}])
        self.put('null-a',[{}]); self.put('null-b',[{}])
        self.put('bad-hash',[{'event_time':1000}])
        self.put('removed',[{'event_time':2000}])
        self.sync()
        orphan = self.store.db.execute("SELECT * FROM recall_catalog WHERE memory_id='removed'").fetchone()
        self.writer.delete('removed')
        with self.store.db:
            self.store.db.execute('INSERT INTO recall_catalog VALUES(?,?,?,?,?,?,?,?)',orphan)
            self.store.db.execute("UPDATE recall_catalog SET revision=99 WHERE memory_id='stale-high' AND chunk_index=0")
            self.store.db.execute("UPDATE recall_catalog SET projection_hash='obsolete' WHERE memory_id='bad-hash'")

    def test_matches_old_grouped_sql_across_mixed_chunks_acl_and_ranges(self):
        self.fixture()
        queries = [RecallHints(weight_min=50,weight_max=50),
                   RecallHints(weight_min=0),RecallHints(weight_max=50),
                   RecallHints(event_time_from=0,event_time_to=200),
                   RecallHints(event_time_from=9,event_time_to=9),
                   RecallHints(event_time_to=0),
                   RecallHints(persons=('a','b'),themes=('travel',)),
                   RecallHints(persons=('a',),themes=('foo','work')),
                   RecallHints(persons=('a',),themes=('travel',),weight_min=50,weight_max=50)]
        scopes = [None,{'requester':'reader'},{'requester':'other'},
                  {'owner':'reader','visibility':['private']},{'visibility':['shared']}]
        for hints in queries:
            for order in ('event_time','weight'):
                for acl in scopes:
                    for limit in (1,2,7,45):
                        with self.subTest(hints=hints,order=order,acl=acl,limit=limit):
                            expected = old_sql_reference(self.store.db,hints,limit,acl,order)
                            actual = self.directory.search(hints,limit,acl,order)
                            self.assertEqual(actual,expected)

    def test_maximum_matching_order_is_independent_of_minimum_representative_chunk(self):
        self.fixture()
        result = self.directory.search(RecallHints(weight_min=50,weight_max=50),limit=3)
        self.assertEqual([(r['memory_id'],r['chunk_index']) for r in result],
                         [('repr',0),('rival',0),('stale-high',1)])

    def test_stale_candidates_continue_until_valid_limit_is_filled(self):
        for i in range(32): self.put('a%02d'%i,[{}])
        self.put('z-valid',[{}])
        self.sync()
        with self.store.db:
            self.store.db.execute("UPDATE recall_catalog SET revision=99 WHERE memory_id LIKE 'a%'")
        result = self.directory.search(RecallHints(weight_min=50,weight_max=50),limit=1)
        self.assertEqual([r['memory_id'] for r in result],['z-valid'])
        self.assertEqual(result,old_sql_reference(self.store.db,RecallHints(weight_min=50,weight_max=50),1))

    def test_ordered_covering_plan_reads_bodies_only_after_distinct_selection(self):
        for i in range(48): self.put('m%03d'%i,[{}],body_size=8192)
        self.sync()
        statements,reads = [],[]
        def authorize(action, table, column, database, source):
            if action==sqlite3.SQLITE_READ and table=='chunks':
                reads.append(column)
                if column=='vector': return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        self.store.db.set_trace_callback(statements.append)
        self.store.db.set_authorizer(authorize)
        try:
            result = self.directory.search(RecallHints(weight_min=50,weight_max=50),limit=3)
        finally:
            self.store.db.set_trace_callback(None)
            self.store.db.set_authorizer(None)
        self.assertEqual([r['memory_id'] for r in result],['m000','m001','m002'])
        body_queries = [q for q in statements if q.startswith('SELECT c.memory_id,c.revision,c.chunk_index,c.text')]
        self.assertEqual(len(body_queries),3)
        self.assertNotIn('vector',reads)
        ordered = next(q for q in statements if q.startswith('SELECT d.memory_id FROM recall_catalog'))
        plan = ' '.join(str(tuple(r)) for r in self.store.db.execute('EXPLAIN QUERY PLAN '+ordered))
        self.assertIn('COVERING INDEX recall_weight_time',plan)
        self.assertIn('COVERING INDEX recall_chunk_identity',plan)
        self.assertNotIn('TEMP B-TREE',plan)

    def test_read_snapshot_survives_committed_writer_between_selection_and_hydration(self):
        self.put('a',[{'event_time':2}]); self.put('b',[{'event_time':1}]); self.sync()
        hints = RecallHints(weight_min=50,weight_max=50)
        expected = old_sql_reference(self.store.db,hints,2)
        fired = []
        def interleave(sql):
            if not fired and sql.startswith('SELECT d.chunk_index FROM recall_catalog'):
                fired.append(True)
                self.writer.delete('a')
                self.put('b',[{'event_time':100,'visibility':'private','owner':'other'}])
        self.store.db.set_trace_callback(interleave)
        try:
            actual = self.directory.search(hints,limit=2)
        finally:
            self.store.db.set_trace_callback(None)
        self.assertTrue(fired)
        self.assertEqual(actual,expected)
        self.assertFalse(self.store.db.in_transaction)
        self.assertEqual(self.directory.search(hints),[])

    def test_streamed_search_preserves_existing_read_transaction(self):
        self.put('a',[{}]); self.sync()
        self.store.db.execute('BEGIN')
        try:
            result = self.directory.search(RecallHints(weight_min=50,weight_max=50),limit=1)
            self.assertEqual([r['memory_id'] for r in result],['a'])
            self.assertTrue(self.store.db.in_transaction)
        finally:
            self.store.db.rollback()


if __name__=='__main__':
    unittest.main(verbosity=2)
