"""Two-stage routing with observable neural probes and independent cheap experts."""
import math
from .tree_runtime import FastNumericalTrees as NumericalTrees
from .expert_retrieval import ExpertMemoryIndex,EXPERT_FEATURES
from .learned_retrieval import rrf

CHEAP_ROUTES=('student','legacy','hybrid','calibrated')
EXPERT_ROUTES=CHEAP_ROUTES+('probe8','probe16','probe8_raw','probe16_raw','probe32_raw','probe24_fused','probe32_fused')
ROUTE_BUDGETS=(0,0,0,0,8,16,8,16,32,24,32)
SCORER_FEATURES=EXPERT_FEATURES+('student_score','neural_observed','neural_probability','neural_logit','probe_reciprocal',
    'neural_rank_reciprocal','neural_gap_to_best','neural_relative_probability')
PRE_FEATURE_COUNT=4+2*len(EXPERT_FEATURES)+6
POST_FEATURE_COUNT=PRE_FEATURE_COUNT+8

def query_regime(row):
    import numpy as np
    x=np.asarray(row['features'])
    return ('zh' if float(x[0,24])>.15 else 'en')+('_sequence' if float(x[:,30].mean())>.5 else '_structured')


def score_order(row,scores):
    return sorted(range(len(row['indices'])),key=lambda j:(-float(scores[j]),row['indices'][j]))


def probe_order(row):
    student=[row['indices'][j] for j in score_order(row,row['student'])]
    legacy=[row['indices'][j] for j in score_order(row,row['legacy'])]
    return rrf([student,row['plain'],legacy],weights=[.45,.4,.15],k=10)[:16]


def scorer_features(row,budget,pair_scores):
    import numpy as np
    order=probe_order(row)[:budget];positions={i:p for p,i in enumerate(order)}
    ranked=sorted(order,key=lambda i:(-pair_scores[i],i));ranks={i:p for p,i in enumerate(ranked)}
    maximum=max((pair_scores[i] for i in order),default=0.)
    minimum=min((pair_scores[i] for i in order),default=0.)
    extra=[]
    for j,i in enumerate(row['indices']):
        observed=i in positions
        prob=float(pair_scores[i]) if observed else 0.
        if not math.isfinite(prob) or not 0<=prob<=1:raise ValueError('invalid neural probability')
        logit=math.log(max(prob,1e-7)/max(1-prob,1e-7))/20 if observed else 0.
        extra.append([float(row['student'][j]),float(observed),prob,logit,1/(1+positions[i]) if observed else 0.,
            1/(1+ranks[i]) if observed else 0.,prob-maximum if observed else 0.,
            (prob-minimum)/max(maximum-minimum,1e-7) if observed else 0.])
    return np.concatenate([np.asarray(row['features']),np.asarray(extra)],axis=1)


def pre_features(row):
    import numpy as np
    x=np.asarray(row['features']);s=np.asarray(row['student']);legacy=np.asarray(row['legacy'])
    order=score_order(row,s);old=score_order(row,legacy);plain=set(row['plain'][:10])
    selected={row['indices'][j] for j in order[:10]};previous={row['indices'][j] for j in old[:10]}
    return np.concatenate(([1.,float(s[order[0]]),float(s[order[0]]-s[order[min(9,len(order)-1)]]),float(np.std(s))],
        x[order[:10]].mean(axis=0),x[order[0]],
        [float(legacy[old[0]]),float(legacy[old[0]]-legacy[old[min(9,len(old)-1)]]),
         len(selected&previous)/10,len(selected&plain)/10,len(previous&plain)/10,min(len(row['indices'])/160,1)]))


def post_features(row,pair_scores):
    import numpy as np
    order=probe_order(row)[:8];p=np.asarray([pair_scores[i] for i in order],dtype=float)
    sorted_values=np.sort(p)[::-1]
    index_pos={i:j for j,i in enumerate(row['indices'])}
    student=np.asarray([row['student'][index_pos[i]] for i in order],dtype=float)
    corr=float(np.corrcoef(p,student)[0,1]) if np.std(p)>1e-8 and np.std(student)>1e-8 else 0.
    return np.concatenate([pre_features(row),[float(p.max()),float(p.mean()),float(p.std()),
        float(sorted_values[0]-sorted_values[min(1,len(p)-1)]),float((p>.5).mean()),float((p>.9).mean()),
        corr,float(np.argmax(p))/max(len(p),1)]])


def all_orders(row,scorer,pair_scores,probe_scorer=None):
    mapping=dict(zip(row['indices'],row['ids']))
    result={'student':[row['ids'][j] for j in score_order(row,row['student'])],
            'legacy':[row['ids'][j] for j in score_order(row,row['legacy'])],
            'hybrid':[mapping[i] for i in row['plain']]}
    for name,budget in [('calibrated',0),('probe8',8),('probe16',16)]:
        if budget and probe_scorer is not None and query_regime(row).endswith('_structured'):
            from .learned_probe import probe_features
            scores=probe_scorer.predict(probe_features(row,budget,pair_scores,scorer))
        else:scores=scorer.predict(scorer_features(row,budget,pair_scores))
        result[name]=[row['ids'][j] for j in score_order(row,scores)]
    for budget in (8,16):
        chosen=sorted(probe_order(row)[:budget],key=lambda i:(-pair_scores[i],i))
        result['probe'+str(budget)+'_raw']=[mapping[i] for i in chosen]+[i for i in result['student'] if i not in {mapping[j] for j in chosen}]
    result['fixed32']=[mapping[i] for i in sorted(row['plain'],key=lambda i:(-pair_scores[i],i))]
    result['probe32_raw']=result['fixed32']
    student=[row['indices'][j] for j in score_order(row,row['student'])]
    for budget in (24,32):
        neural=sorted(row['plain'][:budget],key=lambda i:(-pair_scores[i],i))
        fused=rrf([student,neural],weights=[.2,.8],k=10)
        result['probe'+str(budget)+'_fused']=[mapping[i] for i in fused]
    return result


class ExpertPolicy:
    def __init__(self,config):
        import numpy as np
        if config.get('schema')!=1 or config.get('feature_names')!=list(EXPERT_FEATURES):raise ValueError('incompatible expert policy')
        self.config=config
        self.legacy=NumericalTrees(config['legacy'],feature_count=24)
        self.student=NumericalTrees(config['student'],feature_count=len(EXPERT_FEATURES))
        self.scorer=NumericalTrees(config['scorer'],feature_count=len(SCORER_FEATURES))
        from .learned_probe import PROBE_FEATURE_COUNT
        self.probe_scorer=NumericalTrees(config['structured_probe_scorer'],feature_count=PROBE_FEATURE_COUNT) if 'structured_probe_scorer' in config else None
        self.pre=[NumericalTrees(t,feature_count=PRE_FEATURE_COUNT) for t in config['pre_router']]
        self.post=[NumericalTrees(t,feature_count=POST_FEATURE_COUNT) for t in config['post_router']]
        if len(self.pre)!=len(EXPERT_ROUTES) or len(self.post)!=len(EXPERT_ROUTES):raise ValueError('invalid expert routers')
        self.cost=float(config.get('cost',0));self.margin=float(config.get('margin',0))
        if not np.isfinite([self.cost,self.margin]).all() or min(self.cost,self.margin)<0:raise ValueError('invalid routing cost')
        self.max_chinese_pairs=int(config.get('max_chinese_pairs',32))
        if self.max_chinese_pairs not in (8,16,32):raise ValueError('invalid Chinese pair cap')
        self.bias=config.get('route_bias',{})
        for key,values in self.bias.items():
            if key not in ('zh_sequence','zh_structured','en_sequence','en_structured') or len(values)!=len(EXPERT_ROUTES) or not np.isfinite(values).all():
                raise ValueError('invalid route calibration')
        self.regime_routers={}
        self.structured_routers={}
        self.support_limit=config.get('max_supported_sequence_document_log')
        if self.support_limit is not None and (not isinstance(self.support_limit,(float,int)) or not math.isfinite(self.support_limit) or self.support_limit<0):
            raise ValueError('invalid routing support limit')
        for key,settings in config.get('regime_routers',{}).items():
            if key not in ('zh_sequence','zh_structured','en_sequence','en_structured'):raise ValueError('invalid router regime')
            before=[NumericalTrees(t,feature_count=PRE_FEATURE_COUNT) for t in settings['pre_router']]
            after=[NumericalTrees(t,feature_count=POST_FEATURE_COUNT) for t in settings['post_router']]
            cost=float(settings['cost']);margin=float(settings['margin']);bias=settings['bias']
            if len(before)!=len(EXPERT_ROUTES) or len(after)!=len(EXPERT_ROUTES) or len(bias)!=len(EXPERT_ROUTES):raise ValueError('invalid regime routers')
            if not np.isfinite([cost,margin,*bias]).all() or min(cost,margin)<0:raise ValueError('invalid regime utility calibration')
            self.regime_routers[key]=(before,after,cost,margin,bias)
        from .route_features import PRE_V2_COUNT,POST_V2_COUNT
        for key,settings in config.get('structured_routers_v2',{}).items():
            if key not in ('zh_structured','en_structured'):raise ValueError('invalid structured router regime')
            before=[NumericalTrees(t,feature_count=PRE_V2_COUNT) for t in settings['pre_router']]
            after=[NumericalTrees(t,feature_count=POST_V2_COUNT) for t in settings['post_router']]
            cost=float(settings['cost']);margin=float(settings['margin']);bias=settings['bias']
            if len(before)!=len(EXPERT_ROUTES) or len(after)!=len(EXPERT_ROUTES) or len(bias)!=len(EXPERT_ROUTES):raise ValueError('invalid structured routers')
            if not np.isfinite([cost,margin,*bias]).all() or min(cost,margin)<0:raise ValueError('invalid structured utility calibration')
            self.structured_routers[key]=(before,after,cost,margin,bias)

    def outside_support(self,row):
        return self.support_limit is not None and query_regime(row)=='en_sequence' and float(row['features'][0][27])>self.support_limit

    def adjust_utilities(self,row,values,*,post=False):
        import numpy as np
        v=np.asarray(values,dtype=float).copy();regime=query_regime(row)
        settings=self.structured_routers.get(regime,self.regime_routers.get(regime))
        cost,margin,bias=settings[2:] if settings else (self.cost,self.margin,self.bias.get(regime,[0.]*len(EXPERT_ROUTES)))
        v+=np.asarray(bias)
        budget=np.asarray(ROUTE_BUDGETS)
        if post:v-=np.maximum(budget-8,0)/16*cost
        else:v-=budget/16*cost+(budget>0)*margin
        if regime.startswith('zh'):
            v[budget>self.max_chinese_pairs]=-np.inf
        return v

    def before_probe(self,row):
        import numpy as np
        if self.outside_support(row):return 'probe32_raw'
        regime=query_regime(row)
        if regime in self.structured_routers:
            from .route_features import pre_features_v2
            models=self.structured_routers[regime][0];x=pre_features_v2(row,self.scorer)[None,:]
        else:models=self.regime_routers.get(regime,(self.pre,self.post))[0];x=pre_features(row)[None,:]
        v=np.array([m.predict(x)[0] for m in models])
        v=self.adjust_utilities(row,v)
        return EXPERT_ROUTES[int(np.argmax(v))]

    def after_probe(self,row,pair_scores):
        import numpy as np
        regime=query_regime(row)
        if regime in self.structured_routers:
            from .route_features import post_features_v2
            models=self.structured_routers[regime][1];x=post_features_v2(row,self.scorer,pair_scores)[None,:]
        else:models=self.regime_routers.get(regime,(self.pre,self.post))[1];x=post_features(row,pair_scores)[None,:]
        v=np.array([m.predict(x)[0] for m in models])
        v=self.adjust_utilities(row,v,post=True)
        return EXPERT_ROUTES[int(np.argmax(v))]

    def simulate(self,row,pair_scores):
        route=self.before_probe(row);pairs=0;first=route
        if route in ('probe32_raw','probe32_fused','probe24_fused'):
            return route,len(row['plain'][:ROUTE_BUDGETS[EXPERT_ROUTES.index(route)]]),first
        if route.startswith('probe'):
            pairs=min(8,len(row['indices']));route=self.after_probe(row,pair_scores)
            if route.startswith('probe16'):pairs=min(16,len(row['indices']))
            if route in ('probe32_raw','probe32_fused','probe24_fused'):
                pairs=len(set(row['plain'][:ROUTE_BUDGETS[EXPERT_ROUTES.index(route)]])|set(probe_order(row)[:8]))
        return route,pairs,first


    def rank(self,row,score_pairs,*,route=None):
        selected=route or self.before_probe(row);first=selected
        if selected not in EXPERT_ROUTES+('fixed32',):raise ValueError('unknown expert route')
        pair_scores={};probes=probe_order(row)
        def score(indices):
            missing=[i for i in indices if i not in pair_scores]
            if not missing:return
            values=score_pairs(missing)
            if len(values)!=len(missing):raise ValueError('invalid reranker output length')
            for i,v in zip(missing,values):
                if isinstance(v,bool) or not math.isfinite(float(v)) or not 0<=float(v)<=1:raise ValueError('invalid neural probability')
                pair_scores[i]=float(v)
        if selected.startswith('probe') and selected not in ('probe32_raw','probe32_fused','probe24_fused'):
            score(probes[:8])
            if route is None:selected=self.after_probe(row,pair_scores)
            if selected.startswith('probe16'):score(probes[:16])
        if selected.endswith('_fused'):
            budget=ROUTE_BUDGETS[EXPERT_ROUTES.index(selected)];chosen=row['plain'][:budget];score(chosen)
            neural=sorted(chosen,key=lambda i:(-pair_scores[i],i))
            student=[row['indices'][j] for j in score_order(row,row['student'])]
            indices=rrf([student,neural],weights=[.2,.8],k=10)
        elif selected in ('fixed32','probe32_raw'):
            score(row['plain']);indices=sorted(row['plain'],key=lambda i:(-pair_scores[i],i))
        elif selected=='hybrid':indices=row['plain']
        elif selected.endswith('_raw'):
            budget=8 if selected.startswith('probe8') else 16
            chosen=sorted(probes[:budget],key=lambda i:(-pair_scores[i],i))
            indices=chosen+[row['indices'][j] for j in score_order(row,row['student']) if row['indices'][j] not in chosen]
        else:
            if selected in ('student','legacy'):scores=row[selected]
            elif selected!='calibrated' and self.probe_scorer is not None and query_regime(row).endswith('_structured'):
                from .learned_probe import probe_features
                scores=self.probe_scorer.predict(probe_features(row,{'probe8':8,'probe16':16}[selected],pair_scores,self.scorer))
            else:scores=self.scorer.predict(scorer_features(row,{'calibrated':0,'probe8':8,'probe16':16}[selected],pair_scores))
            indices=[row['indices'][j] for j in score_order(row,scores)]
        trace={'route':'expert-cascade','selected':selected,'initial_route':first,
                         'reranker_pairs':len(pair_scores),'candidate_limit':len(row['indices'])}
        return indices,trace


class AdaptiveExpertIndex(ExpertMemoryIndex):
    def __init__(self,*args,experts,**kwargs):
        self.experts=experts
        super().__init__(*args,legacy=experts.legacy,**kwargs)

    def search(self,query,*,limit=10,allowed=None,recent=None,contexts=None,route=None):
        if type(limit) is not int or not 1<=limit<=self.candidate_limit:raise ValueError('invalid limit')
        c=self.expert_candidates(query,allowed=allowed)
        if not c['indices']:
            self.last_trace={'route':'expert-cascade','reranker_pairs':0,'selected':'student'};return []
        row={'query':query,'indices':c['indices'],'ids':[self.documents[i]['id'] for i in c['indices']],
             'features':c['expert_features'],'plain':c['plain'][:32],'legacy':c['legacy_scores'],
             'student':self.experts.student.predict(c['expert_features'])}
        def score_pairs(indices):
            if self.reranker is None:raise RuntimeError('trained reranker required')
            return self.reranker.score(query,[self.rerank_text(i,query) for i in indices])
        indices,self.last_trace=self.experts.rank(row,score_pairs,route=route)
        return [{**self.documents[i],'score':1/(p+1),'source':'learned-experts'} for p,i in enumerate(indices[:limit])]
