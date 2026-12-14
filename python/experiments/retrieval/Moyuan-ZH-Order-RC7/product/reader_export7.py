"""Resume the post-commit public reader export and verify the one-line exporter repair."""
import gzip
import hashlib

def verify_sources(root,plan):
    for name,expected in plan['code'].items():
        current=(root/'product'/name).read_bytes()
        if hashlib.sha256(current).hexdigest()==expected:
            continue
        assert name=='evaluate7.py'
        original=gzip.decompress((root/'logs/frozen-evaluate7.py.gz').read_bytes())
        assert hashlib.sha256(original).hexdigest()==expected
        marker=b'def reader_inputs(test,corpus,answers,gold,rows):'
        prefix,sign,body=original.partition(marker)
        assert sign and body.count(b'    import re')==1
        repaired=prefix+sign+body.replace(b'    import re',b'    import collections,re',1)
        assert current==repaired

def main():
    from env7 import ROOT,LOG,src,read,readzip,sha,save,fingerprint
    from evaluate7 import reader_inputs
    commit=read(LOG/'committed.json')
    assert sha(LOG/'ready.json')==commit['ready'] and sha(LOG/'rankings.gz')==commit['sha']
    verify_sources(ROOT,read(LOG/'ready.json'))
    expected=read(LOG/'split.json')['hashes']
    corpus,questions,details=src.locomo()
    rows=readzip(LOG/'rankings.gz');gold=readzip(LOG/'gold.gz')
    assert fingerprint(gold)==expected['gold']
    loc=[r for r in rows if r['source']=='locomo']
    assert all(fingerprint(corpus[g])==expected['corpus'][g] for g in {r['group'] for r in loc})
    assert all(set(details[r['id']]['gold'])==set(gold[r['id']]) for r in loc)
    qs=[questions[r['id']] for r in loc]
    reader_inputs(qs,corpus,{q['id']:details[q['id']]['answer'] for q in qs},gold,rows)
    save(LOG/'reader-export-repair.json',{'committed':commit['sha'],'frozen_source':sha(LOG/'frozen-evaluate7.py.gz'),'exporter':sha(ROOT/'product/evaluate7.py'),'inputs':sha(LOG/'reader-inputs.json.gz'),'locomo_questions':len(loc)})
if __name__=='__main__':main()
