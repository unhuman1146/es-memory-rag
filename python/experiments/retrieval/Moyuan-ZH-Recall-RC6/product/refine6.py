"""Compare content-first rendering to wider excerpts on the same old development queries."""
import itertools,collections
import numpy as np,torch
from env6 import *
from shared_eval import local_models,quality
import moyuan_record_memory as rc
def main():
    while not (LOG/'development.json').exists():time.sleep(2)
    cases=readzip(TMP/'old-candidates.gz');lost={r['id']:r['evidence'] for r in read(LOG/'diagnosis.json')}
    assert len(lost)==8
    rows={r['id']:r for r in cases};model=local_models()[1];all_scores={}
    previous=read(LOG/'development.json')
    for k in itertools.product((False,True),(2200,2600,3120,3900,9600)):
        all_scores[('compact' if k[0] else 'plain',k[1])]=readzip(TMP/f'dev-{int(k[0])}-{k[1]}.gz')
    for view,budget in itertools.product(('content','speaker'),(2050,2350,2600)):
        opts={'compact':view=='content','content_first':view=='content','speaker_first':view=='speaker','budget':budget}
        path=TMP/f'dev-{view}-{budget}.gz';out=[]
        if path.exists():out=readzip(path)
        else:
            for r in sorted(cases,key=lambda r:digest(view+str(budget)+r['id'])):
                torch.cuda.synchronize();a=time.perf_counter()
                vals,tr=rc.record_scores(model,r['query'],r['refs'],opts)
                torch.cuda.synchronize();ms=(time.perf_counter()-a)*1000
                out.append({'id':r['id'],'values':vals,'estimate_ms':ms+r['fetch_ms'],'tokens':tr['physical_tokens'],'width':tr['width']})
            save(path,out)
        all_scores[view,budget]=out;print('render',view,budget,round(np.quantile([v['estimate_ms'] for v in out],.95),1),flush=True)
    table={};ranks={}
    for (view,budget),out in all_scores.items():
        for weight in (.65,.75,.82,.85,.9,.96,1.):
            vals=[];recovered={};lat=[]
            for s in out:
                r=rows[s['id']];active=r['kind']=='record' and sum(bool(rc.ISO.match(t)) for t in r['raw'])*2>=len(r['raw'])
                order=rc.rerank(r['base'],r['probes'],s['values'],weight) if active else r['rc5']
                vals.append(quality(order[:10],r['gold']))
                if active:lat.append(s['estimate_ms'])
                if s['id'] in lost:
                    k=lost[s['id']];recovered[k]=order.index(k)+1
            nd,rec=np.mean(vals,axis=0);k=f'{view}/{budget}/{weight}';ranks[k]=recovered
            table[k]={'recovered':sum(v<=10 for v in recovered.values()),'ndcg':float(nd),'recall':float(rec),'p95_est':float(np.quantile(lat,.95))}
    # Reserve 15 ms of headroom against a change in the held-out distribution.
    pool=[k for k,v in table.items() if v['p95_est']<=235] or list(table)
    def utility(k):
        v=table[k];return (v['recovered'],v['recall']+.45*v['ndcg']-.000035*v['p95_est'])
    k=max(pool,key=utility);view,budget,weight=k.split('/')
    policy={'compact':view in ('content','compact'),'content_first':view=='content','speaker_first':view=='speaker','budget':int(budget),'weight':float(weight)}
    save(LOG/'fitted.json',{'utc':time.time(),'policy':policy,'key':k,'summary':table[k],'ranks':ranks[k],'table':table,'training_n':len(cases),
        'fixed':np.mean([quality(r['fixed'],r['gold']) for r in cases],axis=0).tolist(),
        'rc5':np.mean([quality(r['rc5'],r['gold']) for r in cases],axis=0).tolist(),'module':sha(ROOT/'product/moyuan_record_memory.py')})
    print('final fit',k,table[k],ranks[k],flush=True)
if __name__=='__main__':main()
