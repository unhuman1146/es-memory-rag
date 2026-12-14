"""Choose the rank and selection policies on historical cases only. Validate by held-out person."""
from env7 import *
import itertools,collections,statistics,math
import numpy as np,torch
from shared_eval import local_models,quality
import moyuan_order_memory as m

def choose(table):
    safe=[(k,v) for k,v in table.items() if v['guards'] and v['p95_est']<=229]
    if not safe:safe=[(k,v) for k,v in table.items() if v['guards']]
    if not safe:raise ValueError('no feasible policy for historical guards')
    return max(safe,key=lambda kv:kv[1]['train_score'])[0]

def main():
    while not (TMP/'development.gz').exists():time.sleep(2)
    cases=readzip(TMP/'development.gz');model=local_models()[1];summaries={};policies={};old=readzip(RC6/'logs/rankings.gz')
    older={r['id']:r for r in old};case_by_id={r['id']:r for r in cases}
    for srcname in ('life','locomo'):
        # Windows containing two named speakers route on structure, independently of dataset names.
        data=[r for r in cases if (r['kind']=='dated_records' if srcname=='life' else r['kind']!='roles' and r['kind']!='dated_records' and m.dialogue(r['raw']))]
        groups=sorted({r['group'] for r in data if r['development']},key=lambda g:digest('cal-7'+g));valset=set(groups[::3]);table={};scored={}
        for mode,budget in (itertools.product(('focus','ends'),(1750,1950,2150,2350,2550)) if srcname=='life' else [('focus',1300),('focus',1950),('focus',2700)]):
            path=TMP/f'fit-{srcname}-{mode}-{budget}.gz'
            if path.exists():out=readzip(path)
            else:
                out=[]
                for r in sorted(data,key=lambda r:digest('grid'+r['id']+str(budget))):
                    ids=r['ids'] if srcname=='life' else [i for i in r['rc6'] if i in r['ids']]
                    views=[r['refs'][r['ids'].index(i)] for i in ids]
                    torch.cuda.synchronize();t=time.perf_counter();scores,tr=m.passages(model,r['query'],views,{'mode':mode,'budget':budget});torch.cuda.synchronize()
                    ms=(time.perf_counter()-t)*1000
                    if r['development']:
                        previous=older[r['id']]['token'];ms+=previous['retrieve_ms'] if srcname=='life' else previous['ms']
                    out.append({'id':r['id'],'scores':scores,'ids':ids[:len(scores)],'ms':ms})
                save(path,out)
            print('dev',srcname,mode,budget,len(out),flush=True)
            scored[mode,budget]=out
            options=(itertools.product((.55,.65,.75,.85),(.60,.75,.85,.95,1.),('rank','logit'),(1.,)) if srcname=='life'
                     else itertools.product((.65,),(.65,.85,1.),('rank','logit'),(.60,.80,1.)))
            for select,order,scale,context in options:
                vals=[];guards={};per={}
                for s in out:
                    r=case_by_id[s['id']];ids=s['ids'];scores=s['scores']
                    boundary=m.rerank(r['base'],ids,scores,select) if srcname=='life' else r['rc6']
                    ranked=m.evidence_order(r['base'],ids,scores,order,scale)
                    if srcname=='locomo':
                        pos={i:j for j,i in enumerate(ranked)};oldpos={i:j for j,i in enumerate(boundary)}
                        ranked=sorted(ids,key=lambda i:-(context/(4+pos[i])+(1-context)/(4+oldpos[i])))
                    rr=m.head_order(boundary,ranked)[:10]
                    if r['guard']:guards[r['guard']]=rr.index(r['guard'])+1 if r['guard'] in rr else 999
                    if r['development']:
                        v=np.subtract(quality(rr,r['gold']),quality(r['rc6'],r['gold']))
                        vals.append((r['group'],*v,s['ms']));per[r['id']]=rr
                def stats(items):
                    if not items:return [0.,0.]
                    return np.mean([[v[1],v[2]] for v in items],axis=0).tolist()
                train=stats([v for v in vals if v[0] not in valset]);valid=stats([v for v in vals if v[0] in valset]);delta=stats(vals)
                tail=np.quantile([v[3] for v in vals],.95)
                key=f'{mode}/{budget}/{select}/{order}/{scale}/{context}'
                # The holdback is disclosed and never enters the choice. Give recall losses additional weight.
                objective=train[0]+.8*train[1]+min(train[1],0.)-.000045*tail
                table[key]={'train_score':objective,'train_delta':train,'validation_delta':valid,'delta':delta,'p95_est':tail,
                           'guards':all(v<=10 for v in guards.values()),'guard_ranks':guards}
        if srcname=='life':key=choose(table)
        else:key=max((k for k in table if table[k]['guards']),key=lambda k:table[k]['train_score'])
        mode,bud,sel,ordval,scale,con=key.split('/')
        policies['records' if srcname=='life' else 'dialogue']={'mode':mode,'budget':int(bud),'select':float(sel),'order':float(ordval),'scale':scale,'context':float(con)}
        summaries[srcname]={'chosen':key,'chosen_results':table[key],'options':table,'heldback_groups':sorted(valset),'development_count':len(data)}
        print('chosen',srcname,key,table[key],flush=True)
    save(LOG/'fit.json',{'utc':time.time(),'policy':policies,'results':summaries,'module':sha(ROOT/'product/moyuan_order_memory.py')})
if __name__=='__main__':main()

