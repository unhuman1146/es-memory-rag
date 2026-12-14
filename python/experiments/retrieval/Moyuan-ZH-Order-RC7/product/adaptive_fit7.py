"""Calibrate shorter record renderings and confidence-sensitive selection on previous questions."""
from env7 import *
import itertools,math,collections
import numpy as np,torch
import moyuan_order_memory as m
from shared_eval import local_models,quality
def main():
    initial=read(LOG/'policy7.json');initial_fit=read(LOG/'fit.json');cases=readzip(TMP/'development.gz');data=[r for r in cases if r['kind']=='dated_records']
    old={r['id']:r for r in readzip(RC6/'logs/rankings.gz')}
    held=set(initial_fit['results']['life']['heldback_groups']);model=local_models()[1];table={}
    options=[('focus',b,0.) for b in (1750,1950,2150,2350,2550)]
    options.extend(('adaptive',b,t) for b,t in itertools.product((1900,2075,2225,2375),(0.,2.5)))
    for mode,budget,threshold in options:
        path=TMP/(f'fit-life-{mode}-{budget}.gz' if mode=='focus' else f'adaptive-{budget}-{threshold}.gz')
        if not path.exists():
            out=[]
            for r in sorted(data,key=lambda r:digest(mode+str(budget)+r['id'])):
                torch.cuda.synchronize();t=time.perf_counter()
                vals,tr=m.passages(model,r['query'],r['refs'],{'mode':mode,'budget':budget,'threshold':threshold})
                torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
                if r['development']:ms+=old[r['id']]['token']['retrieve_ms']
                out.append({'id':r['id'],'scores':vals,'ids':r['ids'][:len(vals)],'ms':ms})
            save(path,out)
        scored={v['id']:v for v in readzip(path)}
        for sw,sscale in itertools.product((.55,.65,.75,.85,.95),('rank','logit')):
            prepared=[]
            for r in data:
                s=scored[r['id']];bound=m.evidence_order(r['base'],s['ids'],s['scores'],sw,sscale)
                prepared.append((r,s,bound))
            if any(r['guard'] and r['guard'] not in b[:10] for r,s,b in prepared):continue
            for ow,oscale in itertools.product((.60,.75,.85,.95,1.),('rank','logit')):
                train=[];test=[];tails=[];guard={}
                for r,s,b in prepared:
                    order=m.head_order(b,m.evidence_order(r['base'],s['ids'],s['scores'],ow,oscale))[:10]
                    if r['guard']:guard[r['guard']]=order.index(r['guard'])+1
                    if r['development']:
                        (test if r['group'] in held else train).append(np.subtract(quality(order,r['gold']),quality(r['rc6'],r['gold'])))
                        tails.append(s['ms'])
                t=np.mean(train,axis=0);v=np.mean(test,axis=0);lat=float(np.quantile(tails,.95))
                key='/'.join(map(str,(mode,budget,sw,sscale,ow,oscale,threshold)))
                table[key]={'train':t.tolist(),'validation':v.tolist(),'ms':lat,'guards':guard}
        print('record calibration',mode,budget,'choices',len(table),flush=True)
    feasible=[k for k,v in table.items() if v['ms']<=229]
    assert feasible
    def utility(k):
        d=table[k];nd,rec=d['train'];return (nd>=0 and rec>=-1e-12,nd+rec+min(rec,0.)-.000025*d['ms'])
    best=max(feasible,key=utility);mode,bud,sw,ss,ow,os,threshold=best.split('/')
    policy={**initial['policy'],'records':{'mode':mode,'budget':int(bud),'select':float(sw),'select_scale':ss,'order':float(ow),'scale':os,'threshold':float(threshold)}}
    save(LOG/'adaptive-calibration.gz',table)
    save(LOG/'selected.json',{'utc':time.time(),'module':sha(ROOT/'product/moyuan_order_memory.py'),'first_fit':sha(LOG/'policy7.json'),'policy':policy,'chosen':best,'calibration':table[best],'compatible_development':True})
    print('final policy',best,table[best],flush=True)
if __name__=='__main__':main()
