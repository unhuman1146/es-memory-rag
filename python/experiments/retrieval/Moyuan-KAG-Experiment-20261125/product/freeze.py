from pathlib import Path
import json,hashlib,datetime,zipfile,csv,io,base64
from experiment_common import BASE,HOME,LOG,ROOT,TMP,SEAL,POLICY,read,write,sha,sample
from challenge import generate
def main():
    wheel=next((BASE.parents[1]/'evidence/dist').glob('moyuan_memory-2.4.7-*.whl'))
    assert sha(wheel)=='85e8aa765f7951b4ca9e1071cff28d735a15d534415a4d1d54fa80c533f94a55'
    assert sha(POLICY)=='cf54148c87ec84897041d6de127d00bf9607456f3f529b6d585c714873026c8b'
    with zipfile.ZipFile(wheel) as z:
        assert z.testzip() is None
        for n in z.namelist():
            if n.startswith('moyuan/') and not n.endswith('/'):assert z.read(n)==(BASE/n).read_bytes()
    groups,items,gold=generate()
    write(TMP/'challenge-docs.json',groups)
    write(TMP/'challenge-queries.json',items)
    write(TMP/'challenge-gold.json',gold)
    sample_ids={g:[q['id'] for q in qs] for g,qs in sample().items()}
    assert len(sample_ids)==16 and all(len(v)==24 for v in sample_ids.values())
    protocol={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'wheel':sha(wheel),'policy':sha(POLICY),'corpus_seal':sha(SEAL/'seal.json'),
        'challenge_hashes':{p.name:sha(p) for p in TMP.glob('challenge-*.json')},'sample_ids':sample_ids,'inputs':{p.name:sha(p) for p in sorted((ROOT/'product').glob('*.py'))},
        'arms':['fixed16','dynamic','kag','kag_cap'],'timing':'one synchronized warm complete index search per method per query; balanced order; no query or result reuse; shared prebuilt document vectors; 192 distinct queries per natural language',
        'quality_gate':'Both natural-language fixed16 paired nDCG gains must be >0 with cluster bootstrap 95% lower >0. Chinese nDCG delta vs dynamic >=-0.005; recall >=-0.01. English p95 <=0.80 x original dynamic. Chinese median <=80ms and p95<=250ms.',
        'coverage':'Synthetic exact/paraphrase complete-chain@2 and @10, no-proof/abstention for missing/conflicting/disallowed evidence, and ordinary routing. Only exact proof traces count as a relation assertion.',
        'release':'2.4.x candidate only; natural source and synthetic diagnostic evaluated separately','raw_label_access':'Natural qrels only in scoring after committed predictions; synthetic generator constructs labels during preparation.'}
    write(LOG/'freeze.json',protocol)
    print(sha(LOG/'freeze.json'))
if __name__=='__main__':main()

