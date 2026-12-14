"""Recompute Chinese metrics, time/identity boundaries and the prior-round exclusion."""
import math
import statistics
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT.parent/'Moyuan-KAG-Experiment-20261125'/'product'))
from experiment_common import SEAL,read,sha,write
LOG=ROOT/'logs'
def main():
    protocol=read(LOG/'protocol.json');committed=read(LOG/'committed.json')
    for n,h in protocol['inputs'].items():assert sha(ROOT/'product'/n)==h
    assert sha(LOG/'committed.json')==read(LOG/'opened.json')['commit']
    assert read(LOG/'opened.json')['time']>=committed['time']>=read(LOG/'selected.json')['time']
    for n,h in committed['files'].items():assert sha(LOG/n)==h
    old=read(ROOT.parent/'Moyuan-KAG-Experiment-20261125'/'logs/freeze.json')
    old_ids={i for ids in old['sample_ids'].values() for i in ids}
    assert not old_ids.intersection(protocol['sample']['zh']+protocol['sample']['en'])
    q={q['id']:q for lang in ('zh','en') for q in read(SEAL/f'test_{lang}.queries.json')}
    corpora=read(SEAL/'corpora.json')
    result=read(LOG/'result.json');gold=read(SEAL/'test_zh.gold.json')
    def quantile(xs,f):
        xs=sorted(xs);n=(len(xs)-1)*f;a=int(n);return xs[a]+(xs[min(a+1,len(xs)-1)]-xs[a])*(n-a)
    seen=set();records=[];english_equal=0;english_count=0
    for path in sorted(LOG.glob('blind-*.json'))+sorted(LOG.glob('regression-*.json')):
        rows=read(path);g=rows[0]['group'];docs={r['id']:r for r in corpora[g]}
        for row in rows:
            query=q[row['id']];assert query['group']==g and row['id'] not in seen
            seen.add(row['id'])
            for arm in ('dynamic','candidate')+(('fixed16',) if 'fixed16' in row else ()):
                ids=row[arm]['ids'];assert len(ids)==len(set(ids))<=10
                for i in ids:
                    m=docs[i]['metadata'];assert m['turn']<query['cutoff'] and m.get('owner',g)==g
            if 'fixed16' in row:records.append(row)
            else:
                english_count+=1
                english_equal+=int(row['dynamic']['ids']==row['candidate']['ids'])
    assert seen==set(protocol['sample']['zh']+protocol['sample']['en'])
    assert [english_equal,english_count]==result['english_top10_equal']
    for arm in result['zh']:
        scores=[];recalls=[];times=[]
        for row in records:
            ids=row[arm]['ids'];want=set(gold[row['id']]);discount=[1/math.log2(i+2) for i in range(10)]
            scores.append(sum(i in want and d or 0 for i,d in zip(ids,discount))/sum(discount[:len(want)]))
            recalls.append(len(set(ids)&want)/len(want));times.append(row[arm]['ms'])
        s=result['zh'][arm]
        for a,b in [(statistics.mean(scores),s['ndcg']),(statistics.mean(recalls),s['recall']),(quantile(times,.5),s['p50']),(quantile(times,.95),s['p95'])]:assert abs(a-b)<1e-8
    write(LOG/'independent.json',{'zh':len(records),'en':len(seen)-len(records),'input_hashes':True,'rankings_committed_before_scoring':True,
                                  'prior_questions_excluded':True,'scope_and_day_checked':True,'metrics_recomputed':True})
if __name__=='__main__':main()

