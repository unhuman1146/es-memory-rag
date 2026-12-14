"""Repair an ambiguous public session identity before unblinding; preserve every original freeze."""
from collections import Counter
import datetime,time
from support import *
import source
import bench

def main():
    corrected=LOG/'external-v2';newtmp=TMP/'external-v2'
    corrected.mkdir(exist_ok=True);newtmp.mkdir(exist_ok=True)
    original=readzip(TMP/'external.gz')
    ambiguous={g for g,items in original['corpus'].items() if len(items)!=len({d['id'] for d in items})}
    plan=LOG/'external-correction-protocol.json'
    assert not (LOG/'committed.json').exists() and not (LOG/'results.json').exists()
    if not plan.exists():save(plan,{'utc':time.time(),'reason':'Two distinct visible sessions share an upstream id, and the host rejected an ambiguous index.',
        'rule':'Exclude histories with any repeated visible upstream session id, then take the next eligible question in the same preregistered hash order.',
        'ambiguous':sorted(ambiguous),'original_protocol':sha(LOG/'protocol.json'),'original_split':sha(LOG/'external-split.json'),
        'frozen':sha(LOG/'frozen.json'),'script':sha(Path(__file__))})
    p=read(plan);assert p['frozen']==sha(LOG/'frozen.json') and p['script']==sha(Path(__file__)) and p['ambiguous']==sorted(ambiguous)
    assert read(LOG/'frozen.json')['protocol']==sha(LOG/'protocol.json')
    assert all(sha(ROOT/'product'/n)==h for n,h in read(LOG/'protocol.json')['code'].items())
    if not (corrected/'external-split.json').exists():
        original_fetch=source.fetch
        def fetch(*args):
            data=original_fetch(*args);out=[]
            for item in data:
                def minute(x):return datetime.datetime.strptime(x[:10]+' '+x[-5:],'%Y/%m/%d %H:%M')
                cut=minute(item['question_date'])
                visible=[k for k,date in zip(item['haystack_session_ids'],item['haystack_dates'],strict=True) if minute(date)<=cut]
                if len(visible)==len(set(visible)):out.append(item)
            return out
        source.fetch=fetch;source.LOG=corrected;source.TMP=newtmp;source.external()
    fresh=readzip(newtmp/'external.gz');old_ids=set(original['corpus']);new_ids=set(fresh['corpus'])
    assert old_ids-new_ids==ambiguous and len(new_ids)==len(old_ids)==48
    entire={q['id']:q for q in fresh['test']}
    assert all(original['corpus'][g]==fresh['corpus'][g] for g in old_ids&new_ids)
    assert all(q==entire[q['id']] for q in original['test'] if q['id'] in new_ids)
    assert all(len(d)==len({r['id'] for r in d}) for d in fresh['corpus'].values())
    for g in ambiguous:assert not (TMP/('r-'+digest(g)[:24]+'.gz')).exists()
    switch=LOG/'external-correction.json'
    if not switch.exists():save(switch,{'utc':time.time(),'plan':sha(plan),'effective_split':sha(corrected/'external-split.json'),
        'removed':sorted(ambiguous),'added':sorted(new_ids-old_ids),'unchanged':len(old_ids&new_ids),'unused_labels_at_replacement':True})
    assert read(switch)['effective_split']==sha(corrected/'external-split.json')
    assert all(sha(newtmp/n)==h for n,h in read(corrected/'external-split.json')['hashes'].items())
    local=readzip(TMP/'local-input.gz');corpus=read(SEAL/'corpora.json');corpus.update(local['corpus']);corpus.update(fresh['corpus'])
    model=bench.local_models();bench.validate(model[1])
    rows=bench.collect(local['test']+fresh['test'],corpus,model,read(LOG/'frozen.json')['policy'])
    save(LOG/'rankings.gz',rows);save(LOG/'committed.json',{'sha':sha(LOG/'rankings.gz'),'freeze':sha(LOG/'frozen.json'),'external_correction':sha(switch),'utc':time.time()})
    # The original evaluator reads the external key only after rankings have been committed.
    original_read=bench.readzip
    bench.readzip=lambda path:original_read(newtmp/path.name if path==TMP/'external-gold.gz' else path)
    save(LOG/'results.json',bench.grade(rows));print('graded',len(rows),flush=True)
if __name__=='__main__':main()
