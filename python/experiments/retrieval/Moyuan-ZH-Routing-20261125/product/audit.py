"""Audit evidence IDs, full timestamps, ordering before unblinding, and reported metrics."""
import collections
from datetime import datetime,timezone,timedelta
import math
import statistics
from shared_eval import LOG, ROOT, TMP, SEAL, read, sha, write
def epoch(s):
    # A few source timestamps are ISO intervals. Use their right endpoint.
    d=datetime.fromisoformat(s.split(' -> ')[-1].replace('Z','+00:00'))
    return (d if d.tzinfo else d.replace(tzinfo=timezone(timedelta(hours=8)))).timestamp()
def qtile(values,p):
    a=sorted(values);n=(len(a)-1)*p;i=int(n)
    return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(n-i)
def main(secondary=False):
    protocol=read(LOG/'protocol.json');split=read(LOG/'split.json')
    assert protocol['split']==sha(LOG/'split.json') and all(sha(ROOT/'product'/k)==h for k,h in protocol['code'].items())
    c=read(LOG/'committed.json');assert c['rankings']==sha(LOG/'rankings.json') and c['selection']==sha(LOG/'selection.json')
    assert read(LOG/'opened.json')['commit']==sha(LOG/'committed.json') and read(LOG/'opened.json')['time']>=c['time']>=read(LOG/'selection.json')['time']
    worlds=[set(v) for v in split['worlds'].values()]
    assert sum(map(len,worlds))==len(set().union(*worlds))
    if secondary:
        f=read(LOG/'adaptive-frozen.json')
        assert f['time']<read(LOG/'opened.json')['time'] and all(sha(ROOT/'product'/n)==h for n,h in f['inputs'].items())
        ac=read(LOG/'adaptive-committed.json');assert ac['freeze']==sha(LOG/'adaptive-frozen.json') and ac['sha']==sha(LOG/'adaptive-rankings.json')
    rows=read(LOG/('adaptive-rankings.json' if secondary else 'rankings.json'));data=read(TMP/'public-inputs.json')
    qs={q['id']:q for k,v in data['questions'].items() if k in ('blind','transfer','date_reg','undated_reg') for q in v}
    assert len(rows)==len(qs)==len(set(r['id'] for r in rows))
    norm=lambda s:''.join(c for c in s.casefold() if c.isalnum())
    known={norm(q['query']) for phase in ('dev','life_dev') for q in data['questions'][phase]}
    new=[norm(q['query']) for phase in ('blind','transfer') for q in data['questions'][phase]]
    assert len(new)==len(set(new)) and not known.intersection(new)
    corpus=read(SEAL/'corpora.json');corpus.update(data['groups'])
    lookup={g:{d['id']:d['metadata'] for d in docs} for g,docs in corpus.items() if g in {q['group'] for q in qs.values()}}
    gold=read(SEAL/'test_zh.gold.json')
    for n in ('blind','transfer'):gold.update(read(TMP/(n+'-labels.json')))
    for row in rows:
        q=qs[row['id']];g=q['group'];src=row['source']
        def visible(m):
            if src.endswith('_reg'):return m.get('owner',g)==g and m['turn']<q['cutoff']
            return m['owner']==g and m['thread']==q['thread'] and epoch(m['turn'])<=epoch(q['cutoff'])
        assert sum(visible(m) for m in lookup[g].values())==row['permitted']
        for arm in ('previous','fixed16','candidate'):
            ids=row[arm]['ids'];assert len(ids)==len(set(ids))<=10
            assert all(visible(lookup[g][i]) for i in ids)
        assert all(visible(lookup[g][i]) for i in gold[row['id']])
    rep=read(LOG/('adaptive-result.json' if secondary else 'result.json'));discount=[1/math.log2(i+2) for i in range(10)]
    for name in ['date_reg','undated_reg','blind','transfer','fresh_undated','fresh_all','life_all','fresh_dated']:
        sub=[r for r in rows if (r['source'] in ('blind','transfer') and (name=='fresh_all' or (name=='fresh_undated' and r['kind']!='dated') or (name=='fresh_dated' and r['kind']=='dated'))) or (name=='life_all' and r['source'].endswith('_reg')) or r['source']==name]
        if not sub:assert name not in rep;continue
        for arm,s in rep[name]['arms'].items():
            m=[];rec=[];lat=[]
            for r in sub:
                want=set(gold[r['id']]);got=r[arm]['ids']
                m.append(sum(v for i,v in zip(got,discount) if i in want)/sum(discount[:len(want)]))
                rec.append(len(set(got)&want)/len(want));lat.append(r[arm]['ms'])
            for x,y in [(statistics.mean(m),s['ndcg']),(statistics.mean(rec),s['recall']),(qtile(lat,.5),s['median']),(qtile(lat,.95),s['p95'])]:assert abs(x-y)<1e-8
    write(LOG/('adaptive-audit.json' if secondary else 'audit.json'),{'rows':len(rows),'policy_frozen_before_primary_open':True,
        'separate_worlds':True,'fresh_distinct_prompts':len(new),'dev_prompt_overlap':0,'full_datetime_scope':True,'metrics_recomputed':True})
if __name__=='__main__':
    import sys
    main('--secondary' in sys.argv)

