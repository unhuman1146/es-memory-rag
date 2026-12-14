import sys,math
from pathlib import Path
root=Path('D:/moyuan-next-20261116');source=root/'moyuan-2.4.1'
sys.path[:0]=[str(source/'tools'),str(source/'src')]
from benchmark_experts import read,write,sha
from moyuan.adaptive_experts import query_regime,ExpertPolicy
out=root/'runs/v241/evaluation'
assert not (out/'frozen-policy.json').exists()
config=read(out/'expert-candidate-policy.json');train=read(out/'calibration-scored.json');dev=read(out/'validation-scored.json')
limit=max(float(r['features'][0][27]) for r in train if query_regime(r)=='en_sequence')+math.log(2)/10
config['experts']['max_supported_sequence_document_log']=limit
policy=ExpertPolicy(config['experts'])
affected=[r['id'] for r in dev if policy.outside_support(r)]
assert not affected, 'support guard changes development predictions; refit and revalidate required'
write(out/'support-guard.json',{'calibration_formula':'max calibration median_document_log + log(2)/10',
    'normalized_log_threshold':limit,'median_document_char_threshold':math.expm1(limit*10),
    'affected_validation_queries':len(affected),'source':'calibration features only, no test inputs',
    'previous_policy_sha256':sha(out/'expert-candidate-policy.json'),'reason':'unfamiliar English sequential corpora use the fixed neural baseline instead of extrapolating a learned chat ranker'})
write(out/'expert-candidate-policy.json',config)
print({'support_limit':limit,'affected_validation_queries':0})
