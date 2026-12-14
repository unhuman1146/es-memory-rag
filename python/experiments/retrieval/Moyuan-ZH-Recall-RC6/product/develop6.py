"""Choose the record policy on previous LifeBench questions only; verify packed attention isolation."""
import ast,collections,itertools,statistics
import numpy as np,torch
from env6 import *
from shared_eval import local_models,quality
import moyuan_record_memory as rc
def check_kernel(model):
    with model._lock,torch.inference_mode():
        model._load();tok=model._tokenizer
        head=model._prefix+tok.encode('<Instruct>: '+model.instruction+'\n<Query>: 上次寄给书店的物品是什么？\n<Document>: ',add_special_tokens=False)
        a=tok.encode('我把蓝色笔记本寄给了书店。',add_special_tokens=False);b=tok.encode('周三去了银行。',add_special_tokens=False)
        pieces=[(a*30)[:200],(a*20)[:75],(b*20)[:60],(a*8)[:24]]
        shape=[];hook=model._model.model.register_forward_pre_hook(lambda m,args,kw:shape.append(tuple(kw['input_ids'].shape)),with_kwargs=True)
        try:score,cost,shared=rc.run_pack(model,head,pieces)
        finally:hook.remove()
        assert shared and cost==sum(n*l for n,l in shape)
        seq=[head+p+model._suffix for p in pieces];batch=tok.pad({'input_ids':seq},padding=True,return_tensors='pt').to(model.device)
        logits=model._model(**batch,logits_to_keep=1,use_cache=False).logits[:,-1,:]
        native=logits[:,[model._no,model._yes]].float().softmax(-1)[:,1].tolist()
        bins=rc.layout([len(p)+len(model._suffix) for p in pieces])[0]
        lane=next(g for g in bins if len(g)>1)
        modified=list(pieces);j=lane[0];modified[j]=[b[0]]*len(modified[j]);other,_,_=rc.run_pack(model,head,modified)
        assert all(other[i]==score[i] for i in range(len(score)) if i!=j),(score,other,lane)
        error=max(abs(x-y) for x,y in zip(native,score));assert error<.04,(native,score)
        return {'native':native,'packed':score,'max_abs_prob_error':error,'cross_segment_bitwise_isolation':True,'lanes':bins,'physical':cost}
def main():
    deadline=time.monotonic()+2400
    while not (TMP/'old-candidates.gz').exists():
        if time.monotonic()>deadline:raise TimeoutError('missing training candidates')
        time.sleep(2)
    cases=readzip(TMP/'old-candidates.gz');old=read(LOG/'diagnosis.json');lost=collections.defaultdict(set)
    for r in old:lost[r['id']].add(r['evidence'])
    model=local_models()[1];save(LOG/'kernel.json',check_kernel(model))
    options=list(itertools.product((False,True),(2200,2600,3120,3900,9600)))
    for compact,budget in options:
        paths=TMP/f'dev-{int(compact)}-{budget}.gz'
        if paths.exists():continue
        out=[]
        for r in sorted(cases,key=lambda r:digest(str(budget)+r['id'])):
            torch.cuda.synchronize();t=time.perf_counter()
            val,tr=rc.record_scores(model,r['query'],r['refs'],{'compact':compact,'budget':budget});torch.cuda.synchronize()
            ms=(time.perf_counter()-t)*1000
            out.append({'id':r['id'],'values':val,'estimate_ms':r['fetch_ms']+ms,'tokens':tr['physical_tokens'],'width':tr['width']})
        save(paths,out);print('dev option',compact,budget,round(np.quantile([r['estimate_ms'] for r in out],.95),1),flush=True)
    rows={r['id']:r for r in cases};table={};details={}
    for compact,budget in options:
        out=readzip(TMP/f'dev-{int(compact)}-{budget}.gz')
        for weight in (.65,.75,.82,.85,.90,.96,1.):
            qv=[];recovered=[];ranks={}
            for v in out:
                r=rows[v['id']];order=rc.rerank(r['base'],r['probes'],v['values'],weight)
                qv.append(quality(order[:10],r['gold']))
                for k in lost[r['id']]:
                    rank=order.index(k)+1;ranks[k]=rank
                    if rank<=10:recovered.append(k)
            key=str((compact,budget,weight));val=np.mean(qv,axis=0)
            table[key]={'ndcg':float(val[0]),'recall':float(val[1]),'recovered':len(recovered),'p95_est':float(np.quantile([x['estimate_ms'] for x in out],.95))}
            details[key]=ranks
    # Development latency adds measured GPU scoring time to the previous measured retrieval time. The blind run measures the whole path.
    eligible=[k for k,v in table.items() if v['p95_est']<=240]
    if not eligible:eligible=list(table)
    def value(k):
        v=table[k];return (v['recovered'],v['recall']+.4*v['ndcg']-.000025*v['p95_est'])
    best=max(eligible,key=value);compact,budget,weight=ast.literal_eval(best)
    summary={'utc':time.time(),'policy':{'compact':compact,'budget':budget,'weight':weight},'options':table,'chosen':best,'dev':len(cases),'replay_ranks':details[best],
             'module':sha(ROOT/'product/moyuan_record_memory.py'),'diagnosis':sha(LOG/'diagnosis.json'),'kernel':sha(LOG/'kernel.json')}
    save(LOG/'development.json',summary);print('chosen',best,table[best],details[best],flush=True)
if __name__=='__main__':main()
