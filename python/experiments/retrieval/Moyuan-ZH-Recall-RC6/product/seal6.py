"""Freeze source, gates and fitted policy before any new ranking is collected."""
from env6 import *
def main():
    split=read(LOG/'split.json')
    plan=LOG/'protocol.json'
    if not plan.exists():
        save(plan,{'utc':time.time(),'pool':sha(RC2/'product/moyuan_budget_router.py'),'split':sha(LOG/'split.json'),
            'training':'96 previous LifeBench undated queries, including the eight known omitted evidence records. Fit only to old candidates and expected evidence.',
            'quality':'Four undated panels each need paired nDCG@10 95% lower bound >0 vs fixed16, Recall delta >=0 on points and 95% lower bound >= -0.01. Also pool Timl by whole world. 5000 cluster bootstrap draws.',
            'recall':'Recover eight known LifeBench pairs. Preserve all four historical LoCoMo ranks, same top ten as RC5 on the previous 64 LongMemEval rows; positive recall difference vs fixed16 and no point loss vs RC5 on new LongMemEval.',
            'latency':'Synchronized hot-index LifeBench with >=1000 visible records, undated AND mixed P95 <250ms. First timings primary, random per-question order, repeat approximately one quarter. Publish other panels separately.',
            'dates':'Dated route stays identical to previous.'})
    while not (LOG/'locked.json').exists():time.sleep(2)
    locked=read(LOG/'locked.json');assert locked['module']==sha(ROOT/'product/moyuan_record_memory.py')
    assert not (LOG/'gold.gz').exists() and not (LOG/'rankings.gz').exists()
    assert all(sha(RC5/n)==v for n,v in read(RC5/'SHA256SUMS.json').items())
    files=('env6.py','diagnose6.py','develop6.py','replay6.py','moyuan_record_memory.py','holdout6.py','evaluate6.py','seal6.py')
    if (ROOT/'product/refine6.py').exists():files+=('refine6.py',)
    save(LOG/'ready.json',{'utc':time.time(),'protocol':sha(plan),'split':sha(LOG/'split.json'),'freeze':sha(LOG/'locked.json'),'code':{k:sha(ROOT/'product'/k) for k in files}})
    print('frozen',flush=True)
if __name__=='__main__':main()
