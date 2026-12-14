"""Real local model / MemoryService integration smoke, not a quality benchmark."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile
import time

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--policy',type=Path)
    parser.add_argument('--installed',action='store_true',help='test installed wheel, without adding source to sys.path')
    args=parser.parse_args()
    if not args.installed:sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    import numpy as np
    import torch
    torch.set_num_threads(4)
    import moyuan
    from moyuan import HumanMessage
    if args.installed:assert 'site-packages' in Path(moyuan.__file__).resolve().parts
    from moyuan.configuration import configured_service
    config={'rag':{'mode':'learned','learned':{
        'embedding_path':str(args.models/'Qwen3-Embedding-0.6B'),
        'reranker_path':str(args.models/'Qwen3-Reranker-0.6B'),
        'device':'cuda','batch_size':8}}}
    if args.policy:config['rag']['learned']['policy_path']=str(args.policy)
    with tempfile.TemporaryDirectory(prefix='moyuan-real-',dir=args.output.parent) as tmp:
        service=configured_service(Path(tmp)/'memory.db',config,lambda _: '')
        factory=service.adapter_factory
        try:
            vectors=factory.embedding.encode_queries(['我平时喜欢喝什么？'])
            assert vectors.shape==(1,1024) and np.isfinite(vectors).all()
            scores=factory.reranker.score('小林喜欢什么饮料？',['小林平时喜欢喝乌龙茶。','明天下午可能下雨。'])
            assert scores[0]>scores[1],scores
            now=time.time()
            for event,who,text in [('a','alice','我喜欢乌龙茶'),('b','bob','我喜欢秘密蓝鲸咖啡'),
                                   ('c','alice','记住：周五下午要去图书馆归还微积分课本')]:
                service.ingest(HumanMessage(event,'dm',who,text,now))
            service.drain()
            t=time.monotonic();context=service.context('dm','alice','我平时喜欢喝什么？')
            cold=time.monotonic()-t
            assert context.count>0 and '乌龙茶' in context.text and '蓝鲸' not in context.text
            trace=factory.last_backend.index.last_trace
            t=time.monotonic();again=service.context('dm','alice','我平时喜欢喝什么？')
            warm=time.monotonic()-t
            assert '乌龙茶' in again.text
            cache={'hits':factory.cache_hits,'misses':factory.cache_misses,'snapshots':len(factory._snapshots)}
            assert cache['hits']>=1,cache
            service.forget('dm','alice')
            assert not factory.embedding._cache
            assert not factory._snapshots
            assert service.context('dm','alice','乌龙茶').count==0
            assert service.context('dm','bob','喜欢什么咖啡').count>0
            result={'quality_benchmark':False,'fixture':'synthetic integration-only assertions',
                'version':moyuan.__version__,'package_file':str(Path(moyuan.__file__).resolve()),
                'installed_wheel':args.installed,
                'real_models':True,'embedding_dimension':vectors.shape[1],
                'reranker_scores':scores,'identity_isolation':True,'forget_verified':True,
                'other_owner_preserved':True,'route_trace':trace,
                'request_seconds':{'first_after_model_load':cold,'warm':warm},
                'snapshot_cache':cache,'snapshot_cache_erased_on_forget':True,
                'reranker_pairs_scored':factory.reranker.pairs_scored,
                'cuda_device':torch.cuda.get_device_name(),
                'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','jieba','safetensors']}}
        finally:service.shutdown()
        assert factory.embedding._model is None and factory.reranker._model is None
        result['models_released_on_shutdown']=True
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
