"""Write the scoring and version gates before any new prediction is available."""
from env5 import *
def main():
    path=LOG/'protocol.json'
    if not path.exists():
        save(path,{'utc':time.time(),'split':sha(LOG/'split.json'),'pool':sha(RC2/'product/moyuan_budget_router.py'),
          'question_controls':'Chinese normalized questions, prior Life bilingual pair ids, previous Chinese LoCoMo annotated turns, previous Chinese LongMemEval ids; English sibling overlaps disclosed.',
          'quality':'Each of the four undated panels: paired nDCG@10 95% lower bound >0 vs same-pool fixed16, Recall point delta >=0 and lower bound >=-0.01. Resample persons, conversations, or histories in 5000 draws.',
          'preserve_longmem':'Reproduce positive Recall improvement on the known 48 and obtain positive Recall delta vs fixed, no Recall loss vs RC4 on fresh LongMemEval.',
          'latency':'Chinese long history LifeBench 1000+ visible records: undated and mixed P95 strictly <250ms. Also report shorter named dialogues and LongMemEval separately; no blanket Chinese latency claim unless all below 250.',
          'old_cases':'Both named misses in first ten, previously recovered two retained. Date route identical.',
          'runtime':'Synchronized GPU wall time of retrieval with a built index. Timed independently in randomized order, first timing primary; 25% deterministic repeat. Index cache construction and first-use costs reported separately.'})
    while not (LOG/'locked.json').exists():time.sleep(2)
    k=read(LOG/'locked.json')
    assert k['module']==sha(ROOT/'product/moyuan_attributed_memory.py') and sha(LOG/'frozen.json')==k['initial_freeze']
    assert all(sha(RC4/n)==v for n,v in read(RC4/'SHA256SUMS.json').items())
    assert not (LOG/'rankings.gz').exists() and not (LOG/'gold.gz').exists()
    files=('evaluate5.py','env5.py','holdout5.py','moyuan_attributed_memory.py','review5.py','develop5.py','seal5.py')
    save(LOG/'ready.json',{'utc':time.time(),'split':sha(LOG/'split.json'),'freeze':sha(LOG/'locked.json'),'protocol':sha(path),'code':{f:sha(ROOT/'product'/f) for f in files}})
    print('ready',flush=True)
if __name__=='__main__':main()
