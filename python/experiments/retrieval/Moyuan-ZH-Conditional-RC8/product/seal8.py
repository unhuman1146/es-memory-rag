from env8 import *
def main():
    freeze=read(LOG/'selected.json');reg=read(LOG/'regression.json')
    assert reg['policy']==sha(LOG/'selected.json') and freeze['module']==sha(ROOT/'product/moyuan_conditional_memory.py')
    verify=read(RC7/'SHA256SUMS.json')
    for k in ('product/moyuan_order_memory.py','logs/selected.json','logs/rankings.gz','logs/gold.gz','logs/rank-gap-replay.json'):
        assert sha(RC7/k)==verify[k]
    files=['env8.py','data8.py','holdout8.py','evaluate8.py','moyuan_conditional_memory.py','collect8.py','fit8.py','regress8.py','seal8.py']
    save(LOG/'ready.json',{'utc':time.time(),'split':sha(LOG/'split.json'),'protocol':sha(LOG/'protocol.json'),'fit':sha(LOG/'selected.json'),'regression':sha(LOG/'regression.json'),'code':{k:sha(ROOT/'product'/k) for k in files}})
if __name__=='__main__':main()

