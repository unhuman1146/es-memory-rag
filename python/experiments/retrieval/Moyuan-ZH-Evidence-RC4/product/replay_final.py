"""Run the shipped scorer on each previous omission, preserving the rank beyond the cutoff."""
from support import *
from shared_eval import local_models,make_index
from moyuan_budget_router import retrieve,rerank
from moyuan_evidence_memory import search,scored_views

def main():
    data=readzip(TMP/'replay.gz');frozen=read(LOG/'frozen.json');policy=frozen['policy'];models=local_models()
    old={(r['qid'],r['record_id']):r for r in read(LOG/'misses.json')['rows']};rows=[]
    for item in data['misses']:
        q=item['q'];docs=data['corpus'][q['group']];ix=make_index(docs,models)
        scope=permit(q,docs);qtext,base,probes,conf=retrieve(ix,q['query'],scope)
        scores,tr=scored_views(ix.reranker,qtext,[docs[i]['text'] for i in probes],conf,policy)
        ranking=[docs[i]['id'] for i in rerank(base,probes[:len(scores)],scores,policy['weight'])]
        direct=[d['id'] for d in search(ix,q['query'],allowed=scope,policy=policy)]
        assert direct==ranking[:10] and sorted(set(item['lost'])&set(direct))==frozen['replay'][q['id']]
        for key in item['lost']:
            prev=old[q['id'],key];rows.append({'query':q['query'],'id':q['id'],'evidence':key,'pool16':prev['fixed_rank'],'rc3':prev['rc3_rank'],
                'rc4':ranking.index(key)+1,'recovered':key in direct,'physical_tokens':tr['padded_tokens']})
        ix.close()
    save(LOG/'replay-final.json',{'n':len(rows),'recovered':sum(r['recovered'] for r in rows),'rows':rows})
    print('verified previous omissions',[(r['rc3'],r['rc4']) for r in rows],flush=True)
if __name__=='__main__':main()
