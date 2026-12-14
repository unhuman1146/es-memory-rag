"""Restart the sealed evaluation from its original fingerprints in a fresh interpreter."""
import importlib
from env5 import *
assert not (LOG/'committed.json').exists() and not (LOG/'gold.gz').exists()
plan=read(LOG/'ready.json')
for name in ('moyuan_attributed_memory.py','holdout5.py','evaluate5.py'):
    assert sha(ROOT/'product'/name)==plan['code'][name]
importlib.invalidate_caches()
sys.modules['moyuan_attributed_memory']=load_file('moyuan_attributed_memory',ROOT/'product/moyuan_attributed_memory.py')
if not (LOG/'restart.json').exists():save(LOG/'restart.json',{'utc':time.time(),'reason':'Sealing worker started before the new module existed. Resolve frozen scorer explicitly in a fresh interpreter.','prior_predictions':len(list(TMP.glob('pred-*.gz'))),'sha':sha(Path(__file__))})
load_file('rc5_public_holdout',ROOT/'product/holdout5.py').main()
