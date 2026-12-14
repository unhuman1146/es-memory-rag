"""Small regressions for explicit native search threading; no throughput claims."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adapters.ann_store import AnnHybridSqliteStore
from adapters.flat_native_store import RawFlatNativeHybridSqliteStore

NATIVE=importlib.util.find_spec('usearch') is not None and importlib.util.find_spec('numpy') is not None
IDENTITY={'provider':'thread-test','model':'two-dimensional','version':'1','dim':2}


class Tokenizer:
    identity='thread-test-tokenizer'
    def tokens(self,text): return str(text).lower().split()


@unittest.skipUnless(NATIVE,'optional usearch/numpy dependencies')
class SearchThreadTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='search-threads-',dir=tempfile.gettempdir())
        self.root=Path(self.tmp.name)

    def tearDown(self): self.tmp.cleanup()

    def test_invalid_inputs_do_not_open_or_create_database_or_snapshot_directory(self):
        for backend in (AnnHybridSqliteStore,RawFlatNativeHybridSqliteStore):
            for value in (0,-1,True,False,1.0,32.0,'32',None):
                with self.subTest(backend=backend.__name__,value=value):
                    db=self.root/'must-not-exist.db'; snapshot=self.root/'must-not-exist'
                    with patch('sqlite3.connect') as connect:
                        with self.assertRaisesRegex(ValueError,'search_threads'):
                            backend(db,snapshot,Tokenizer(),search_threads=value)
                        connect.assert_not_called()
                    self.assertFalse(db.exists())
                    self.assertFalse(snapshot.exists())

    def check_native_calls(self,backend,explicit):
        from usearch.index import Index
        kwargs={} if explicit is None else {'search_threads':explicit}
        expected=1 if explicit is None else explicit
        store=backend(self.root/f'{backend.__name__}-{expected}.db',
                      self.root/f'{backend.__name__}-{expected}',Tokenizer(),**kwargs)
        calls=[]
        try:
            self.assertEqual(store.search_threads,expected)
            for i,vector in enumerate(([1.,0.],[.8,.6],[0.,1.],[-1.,0.])):
                store.upsert(str(i),1,[str(i)],[vector],
                    {'_embedding_identity':IDENTITY,'visibility':'shared'},str(i))
            if backend is RawFlatNativeHybridSqliteStore:
                # Wrap the actual module-level native function before the flat
                # loader binds it, so inherited config is checked end to end.
                native=store._raw_search
                def raw_spy(*args,**kw):
                    calls.append(dict(kw)); return native(*args,**kw)
                store._raw_search=raw_spy
                store.build_flat(IDENTITY)
                result=store.search([1.,0.],2,{'_embedding_identity':IDENTITY})
            else:
                store.build_ann(IDENTITY,threads=1,shard_size=2)
                native=Index.search
                def native_spy(index,*args,**kw):
                    calls.append(dict(kw)); return native(index,*args,**kw)
                with patch.object(Index,'search',new=native_spy):
                    result=store.search([1.,0.],2,{'_embedding_identity':IDENTITY})
            self.assertEqual([r['memory_id'] for r in result],['0','1'])
            self.assertTrue(calls)
            self.assertEqual({call['threads'] for call in calls},{expected})
            self.assertTrue(all(call['exact'] is True for call in calls))
        finally: store.close()

    def test_ann_default_one_and_explicit_32_reach_native_search(self):
        for value in (None,32):
            with self.subTest(search_threads=value): self.check_native_calls(AnnHybridSqliteStore,value)

    def test_raw_flat_inherits_default_one_and_explicit_32_through_native_function(self):
        for value in (None,32):
            with self.subTest(search_threads=value): self.check_native_calls(RawFlatNativeHybridSqliteStore,value)


if __name__=='__main__': unittest.main(verbosity=2)
