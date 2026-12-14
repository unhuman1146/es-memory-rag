"""Prespecified post-seal diagnostic: matched token budget with prefix-only vs selected excerpts."""
import collections
import gc
import statistics
import time
import torch
from holdout import LOG,ROOT,TMP,SEAL,read,readzip,save,sha,digest
from shared_eval import local_models,make_index,quality
import moyuan_token_memory as mod
from moyuan_budget_router import retrieve,rerank

def main():
    commit=read(LOG/'committed.json');assert sha(LOG/'rankings.gz')==commit['sha']
    data=readzip(TMP/'inputs.gz');corpora=read(SEAL/'corpora.json');corpora.update(data['external'])
    keys=readzip(TMP/'test-gold.gz');model=local_models();policy=read(LOG/'frozen.json')['policy']
    mainrows={r['id']:r for r in readzip(LOG/'rankings.gz')};results={}
    selector=mod.focused
    for src in ('life','locomo'):
        groups=collections.defaultdict(list)
        for q in data['items']['test']:
            if q['kind']=='undated' and q['source']==src:groups[q['group']].append(q)
        out=[]
        for g in sorted(groups,key=lambda g:digest('rc3-excerpt-world:'+g))[:2]:
            index=make_index(corpora[g],model)
            for q in sorted(groups[g],key=lambda q:digest('rc3-excerpt-q:'+q['id']))[:8]:
                scope=[i for i,d in enumerate(index.documents) if d['metadata'].get('owner',g)==g and d['metadata']['turn']<q['cutoff']]
                text,base,probes,confidence=retrieve(index,q['query'],scope);docs=[index.documents[i]['text'] for i in probes]
                scores={};costs={};ids={};traces={}
                for arm in sorted(('focused','head'),key=lambda a:digest(q['id']+a)):
                    try:
                        if arm=='head':mod.focused=lambda tokens,width,*other:tokens[:width]
                        torch.cuda.synchronize();start=time.perf_counter()
                        prob,tr=mod.score_budget(index.reranker,text,docs,confidence,policy)
                        torch.cuda.synchronize();costs[arm]=(time.perf_counter()-start)*1000
                    finally:mod.focused=selector
                    ids[arm]=[index.documents[i]['id'] for i in rerank(base,probes[:len(prob)],prob,policy['weight'])[:10]]
                    scores[arm]=quality(ids[arm],keys[q['id']]);traces[arm]=tr
                assert ids['focused']==mainrows[q['id']]['token']['ids']
                assert traces['focused']['padded_tokens']==traces['head']['padded_tokens']
                pool={index.documents[i]['id'] for i in probes};gold=set(keys[q['id']])
                # Also account for the unchanged base tail that can be returned when fewer than ten probes fit.
                out.append({'id':q['id'],'group':g,'quality':scores,'tokens':traces['focused']['padded_tokens'],
                    'passage_count':traces['focused']['excerpted'],'pool_evidence':len(pool&gold),'total_evidence':len(gold),'rerank_ms':costs})
            index.close();gc.collect()
        results[src]={'n':len(out),'rows':out,'focused_ndcg':statistics.mean(r['quality']['focused'][0] for r in out),
            'head_ndcg':statistics.mean(r['quality']['head'][0] for r in out),'focused_recall':statistics.mean(r['quality']['focused'][1] for r in out),
            'head_recall':statistics.mean(r['quality']['head'][1] for r in out),'pool_coverage':statistics.mean(r['pool_evidence']/r['total_evidence'] for r in out)}
        print('excerpt check',src,len(out),flush=True)
    save(LOG/'excerpt-check.json',results)
if __name__=='__main__':main()
