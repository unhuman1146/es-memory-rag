"""Low-cost per-query budget selection and scope-limited neighboring evidence."""
import math
import re
from moyuan.adaptive_experts import probe_order
from moyuan.learned_retrieval import rrf
from moyuan_chinese import chinese
from moyuan_kag_learned import KagLearnedFactory
from moyuan_route3 import bucket,search,RoutedBackend,ProfileFactory,adjacent

def feature(name,query,count):
    if name=='visible':return count
    if name=='length':return len(query)
    if name=='continuity':return int(bucket(query)=='continuity')
    return 0

def expand(docs,ordered,allowed,weight):
    if not weight or not ordered:return ordered
    permitted=set(allowed);votes={}
    for pos,i in enumerate(ordered[:5]):
        mi=docs[i].get('metadata',{});session=mi.get('session')
        if session is None:continue
        for j in (i-1,i+1):
            if j not in permitted:continue
            mj=docs[j].get('metadata',{})
            if (session,mi.get('thread'),mi.get('owner'))!=(mj.get('session'),mj.get('thread'),mj.get('owner')):continue
            votes[j]=votes.get(j,0)+1/(3+pos)
    if not votes:return ordered
    neighbors=sorted(votes,key=lambda j:(-votes[j],j))
    return rrf([ordered,neighbors],weights=[1-weight,weight],k=5)

def one_pass(index,query,current,route):
    c=index.expert_candidates(query,allowed=current)
    if not c['indices']:return []
    row={'query':query,'indices':c['indices'],'ids':[index.documents[i]['id'] for i in c['indices']],
         'features':c['expert_features'],'plain':c['plain'][:32],'legacy':c['legacy_scores'],
         'student':index.experts.student.predict(c['expert_features'])}
    n=16 if route=='neural16' else 8
    probes=probe_order(row)[:n];probs=index.reranker.score(query,[index.rerank_text(i,query) for i in probes]);scores=dict(zip(probes,probs))
    ordered,trace=index.experts.rank(row,lambda ix:[scores[i] for i in ix],route='probe'+str(n))
    index.last_trace={**trace,'selected':'zh_single_batch_'+str(n)}
    return ordered

def adaptive_search(index,query,*,limit=10,allowed=None,policy=None):
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:raise ValueError('invalid limit')
    current=list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in current):raise ValueError('invalid scope')
    if not current or not chinese(query) or bucket(query)=='dated':
        return search(index,query,allowed=current,limit=limit,policy={'continuity':'direct','plain':'direct'})
    side='left' if feature(policy['feature'],query,len(current))<=policy['threshold'] else 'right'
    route,weight=policy[side]
    if route in ('neural8','neural16'):
        ordered=one_pass(index,query,current,route)[:limit]
    else:
        found=search(index,query,allowed=current,limit=limit,forced=route)
        if not weight:return found
        mapping={index.documents[i]['id']:i for i in current}
        ordered=[mapping[d['id']] for d in found]
    ordered=expand(index.documents,ordered,current,weight)
    return [{**index.documents[i],'score':1/(p+1),'source':'adaptive-chinese-memory'} for p,i in enumerate(ordered[:limit])]

class AdaptiveBackend(RoutedBackend):
    def search(self,query,*,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:self.index=self._build()
        return adaptive_search(self.index,query,limit=min(limit,self.index.candidate_limit),policy=self.policy)

class AdaptiveFactory(ProfileFactory):
    def _backends(self,documents):
        prev=KagLearnedFactory._backends(self,documents)['hybrid']
        if self.experts is None:raise ValueError('original expert weights required')
        self.last_backend=AdaptiveBackend(prev._build,self.route_policy)
        return {'hybrid':self.last_backend}
def from_config(config,*,memory_profile='general'):
    if memory_profile in ('general','group_chat'):return KagLearnedFactory.from_config(config)
    if memory_profile!='personal_timeline':raise ValueError('unknown memory profile')
    from moyuan_adaptive_zh_policy import POLICY
    result=AdaptiveFactory.from_config(config);result.route_policy=POLICY.copy();return result

