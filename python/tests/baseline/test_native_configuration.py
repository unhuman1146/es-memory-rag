"""Public precision choice remains explicit and preserves the original DB."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adapters.native_configuration import open_native_store
from adapters.flat_native_store import RawFlatNativeHybridSqliteStore
from adapters.quantized_flat_store import QuantizedFlatNativeHybridSqliteStore


class Tokenizer:
    identity='configuration-test-tokenizer'
    def tokens(self,text):return text.split()


class ConfigurationTests(unittest.TestCase):
    def test_default_is_f32_and_precision_directories_are_separate(self):
        with tempfile.TemporaryDirectory(prefix='precision-choice-') as root:
            folder=Path(root)
            self.assertEqual(folder.parent.resolve(), Path(tempfile.gettempdir()).resolve())
            default=open_native_store(folder/'data.db',folder/'snapshots',Tokenizer())
            try:
                self.assertIs(type(default),RawFlatNativeHybridSqliteStore)
                self.assertEqual(default.search_threads,1)
                self.assertEqual(default.snapshot_dir,folder/'snapshots'/'f32')
                original_id=default.database_id
            finally:default.close()
            for precision in ('i8','f16'):
                with self.subTest(precision=precision):
                    store=open_native_store(folder/'data.db',folder/'snapshots',Tokenizer(),
                                            precision=precision,search_threads=32)
                    try:
                        self.assertIs(type(store),QuantizedFlatNativeHybridSqliteStore)
                        self.assertEqual(store.storage_dtype,precision)
                        self.assertEqual(store.search_threads,32)
                        self.assertEqual(store.database_id,original_id)
                        self.assertEqual(store.snapshot_dir,folder/'snapshots'/precision)
                    finally:store.close()
            self.assertTrue((folder/'snapshots'/'f32').is_dir())

    def test_invalid_or_automatic_precision_never_opens_database(self):
        with patch('sqlite3.connect',side_effect=AssertionError('must reject before DB mutation')):
            for precision in ('auto','bf16',None,8,True):
                with self.subTest(precision=precision),self.assertRaises(ValueError):
                    open_native_store('unused.db','unused-snapshots',precision=precision)


if __name__=='__main__':unittest.main()
