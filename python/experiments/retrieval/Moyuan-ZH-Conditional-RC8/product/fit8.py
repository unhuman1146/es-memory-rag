"""Calibrate only on past questions. Keep the sealed judgments outside this process."""
from env8 import *
import itertools,math,collections
import numpy as np,torch
from shared_eval import local_models,quality
import moyuan_conditional_memory as m

def role_utility(v):
    d,r=v['train'];vd,vr=v['validation'];p=v['policy']
    return (v['sentinels']+v['recovered'],min(r,vr)>=0,min(d,vd)>=0,
            r+.40*d-.00035*v['extra'],p['minimum'],p['measure']=='log_odds',p['margin'])

def statistics(rows,orders):
    vals=[];guard=[];miss=[]
    for r,new in zip(rows,orders,strict=True):
        if r['development']:
            vals.append((r['group'],np.subtract(quality(new[:10],r['gold']),quality(r['order'][:10],r['gold']))))
        if r['guard']:guard.append(r['guard'] in new[:10])
        if r['missing']:miss.append(r['missing'] in new[:10])
    groups=sorted({x[0] for x in vals},key=lambda x:digest('rc8-dev-split'+x));hold=set(groups[::3])
    def mean(ix):return np.mean([d for g,d in vals if ix(g)],axis=0).tolist()
    return dict(train=mean(lambda g:g not in hold),validation=mean(lambda g:g in hold),all=mean(lambda g:True),sentinels=sum(guard),recovered=sum(miss))

def main():
    while not (TMP/'training.gz').exists():time.sleep(2)
    rows=readzip(TMP/'training.gz');model=local_models()[1];chosen={};tables={}
    for family in ('records','dialogue','roles'):
        data=[r for r in rows if r['kind']=={'records':'dated_records','dialogue':'dialogue_order','roles':'roles'}[family]]
        table=[];all_guard=sum(bool(r['guard']) for r in data);all_missing=sum(bool(r['missing']) for r in data)
        def candidate(cfg,orders,extra,ms):
            stat=statistics(data,orders);stat.update(policy=dict(cfg),extra=float(extra),scoring_p95=float(ms))
            table.append(stat)
        if family=='records':
            for view,budget in itertools.product(('adaptive','focus','note','meaning','body','fields','ends'),(1850,2075,2250)):
                path=TMP/f'record-{view}-{budget}.gz'
                cfg=dict(mode='adaptive' if view in ('note','meaning') else view,view=view,budget=budget,threshold=2.5)
                if path.exists():measures=readzip(path)
                else:
                    measures=[]
                    for r in data:
                        docs=[m.record_view(t,view) for t in r['refs']]
                        torch.cuda.synchronize();start=time.perf_counter();v,tr=m.prior.passages(model,r['query'],docs,cfg);torch.cuda.synchronize()
                        measures.append((v,(time.perf_counter()-start)*1000))
                    save(path,measures)
                latency=np.quantile([v[1] for v in measures],.95)
                for sw,ss,ow in itertools.product((.35,.50,.65,.75,.85,.95),('rank','logit'),(.65,.80,.95)):
                    cfg.update(select=sw,selection_scale=ss,order=ow,scale='rank')
                    orders=[m.select_records(r['base'],r['ids'][:len(scores)],scores,cfg) for r,(scores,_) in zip(data,measures)]
                    candidate(cfg,orders,0,latency)
                print('grid',family,view,budget,max(v['sentinels']+v['recovered'] for v in table),flush=True)
        elif family=='dialogue':
            for dep in (3,5,7,9):
                budget=180+110*dep
                cfg=dict(depth=dep,budget=budget,mode='focus',order=.65,scale='logit',context=.8)
                measured=[]
                for r in data:
                    ids=r['selection'][:dep];docs=[r['refs'][r['ids'].index(i)] for i in ids]
                    torch.cuda.synchronize();t=time.perf_counter();v,_=m.prior.passages(model,r['query'],docs,cfg);torch.cuda.synchronize()
                    measured.append((v,(time.perf_counter()-t)*1000))
                for trigger,mix,order in itertools.product((.30,.50,.62,.72,.82,.90),(.65,.8,1.),(.65,.85)):
                    cfg.update(trigger=trigger,context=mix,order=order)
                    orders=[];lat=[];reads=[]
                    for r,(vals,ms) in zip(data,measured):
                        ids=m.reread(r['selection'],r['ids'],r['scores'],r['conf'],cfg);reads.append(bool(ids))
                        orders.append(m.context_order(r['base'],r['selection'],ids,vals if ids else [],cfg))
                        lat.append(ms if ids else 0.)
                    candidate(cfg,orders,np.mean(reads),np.quantile(lat,.95))
                print('grid',family,dep,flush=True)
        else:
            cutoffs=[('log_odds',v) for v in (.7,1.5,2.5,4.,6.)]+[('probability',v) for v in (.0001,.0007,.02,.20)]
            for start,end,minimum,(measure,margin),max_conf in itertools.product((6,7,8,9),(13,16),(0.,.0001,.001,.05),cutoffs,(.65,.85,1.)):
                cfg=dict(start=start,end=end,minimum=minimum,measure=measure,margin=margin,max_conf=max_conf,swaps=1)
                orders=[];reads=[]
                for r in data:
                    ids=m.boundary_docs(r['selection'],r['ids'],cfg) if r['conf']<=max_conf else []
                    scores=[r['fixed'][r['ids'].index(i)] for i in ids];reads.append(len(ids))
                    orders.append(m.boundary_order(r['selection'],ids,scores,cfg) if ids else r['selection'])
                candidate(cfg,orders,np.mean(reads),0.)
        def utility(v):
            d,r=v['train'];p=v['policy']
            safety=v['sentinels']+v['recovered']
            if family=='dialogue':
                # Favor the cheaper conditional read among historically equivalent orderings.
                return (safety,v['extra']<.95 and v['extra']>0,d>=-.002,d-.00010*v['scoring_p95']-.003*v['extra'])
            if family=='records':return (safety,d>=-.002 and r>=-.002,d+1.3*r-.00008*v['scoring_p95'])
            return role_utility(v)
        winner=max(table,key=utility);chosen[family]=winner['policy'];tables[family]=winner
        save(LOG/(family+'-grid.gz'),table)
        print('best',family,winner,flush=True)
    save(LOG/'selected.json',{'utc':time.time(),'policy':chosen,'development':tables,'module':sha(ROOT/'product/moyuan_conditional_memory.py')})
def recalibrate_roles():
    # Reuse the measured score grid after reviewing the held-back development groups.
    fit=read(LOG/'selected.json');winner=max(readzip(LOG/'roles-grid.gz'),key=role_utility)
    assert fit['module']==sha(ROOT/'product/moyuan_conditional_memory.py') and not (LOG/'ready.json').exists()
    fit['utc']=time.time();fit['policy']['roles']=winner['policy'];fit['development']['roles']=winner
    stage=TMP/'confirmed-role-fit.json';save(stage,fit);stage.replace(LOG/'selected.json')

if __name__=='__main__':
    import sys
    if '--reuse-role-grid' in sys.argv:recalibrate_roles()
    else:main()

