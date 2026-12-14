"""Installed-wheel real-model check for structured probe dispatch, not quality evidence."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch,moyuan
    torch.set_num_threads(4)
    from moyuan.adaptive_experts import AdaptiveExpertIndex,ExpertPolicy
    from moyuan.adapters.qwen3 import Qwen3Embedding,Qwen3Reranker
    assert 'site-packages' in Path(moyuan.__file__).resolve().parts
    policy=ExpertPolicy(json.loads(a.policy.read_text(encoding='utf-8'))['experts'])
    assert policy.probe_scorer is not None and set(policy.structured_routers)=={'zh_structured','en_structured'}
    embedding=Qwen3Embedding(a.models/'Qwen3-Embedding-0.6B',device='cuda',cache_entries=0)
    reranker=Qwen3Reranker(a.models/'Qwen3-Reranker-0.6B',device='cuda',batch_size=32)
    docs=[{'id':'tea','text':'Lin prefers oolong tea.','metadata':{'kind':'profile','chronological':False}},
          {'id':'work','text':'Lin works as a mathematics teacher.','metadata':{'kind':'profile','chronological':False}},
          {'id':'trip','text':'Lin visited a library on Friday.','metadata':{'kind':'event','chronological':False}}]
    index=AdaptiveExpertIndex(docs,embedding,reranker,experts=policy)
    try:
        start=reranker.pairs_scored;forced=index.search('What drink does Lin prefer?',route='probe8');forced_trace=dict(index.last_trace)
        assert len(forced)==3 and reranker.pairs_scored-start==3 and forced_trace['selected']=='probe8'
        assert forced[0]['id']=='tea'
        dynamic=index.search('What drink does Lin prefer?');dynamic_trace=dict(index.last_trace)
        assert dynamic and set(d['id'] for d in dynamic)<={'tea','work','trip'}
        data={'version':moyuan.__version__,'installed_package':str(Path(moyuan.__file__).resolve()),
              'real_models':True,'quality_benchmark':False,'forced_probe_trace':forced_trace,'dynamic_trace':dynamic_trace,
              'structured_router_and_probe_loaded':True,'tiny_corpus_path_verified':True,'total_neural_pairs':reranker.pairs_scored}
    finally:index.close();embedding.close();reranker.close()
    a.output.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8');print(json.dumps(data),flush=True)

if __name__=='__main__':main()
