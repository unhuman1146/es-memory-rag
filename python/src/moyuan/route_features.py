"""Observable query intent and candidate disagreement; no corpus identity or labels."""
import re
import numpy as np

_INTENTS=tuple(re.compile(p,re.I) for p in (
    r'为什么|原因|为何|\bwhy\b|\breason',
    r'如何|怎样|怎么|\bhow\b',
    r'什么时候|哪年|哪天|日期|时间|\bwhen\b|\bdate\b|\byear\b',
    r'哪里|哪儿|地点|城市|住在|\bwhere\b|\bcity\b|\blive[sd]?\b',
    r'谁|什么人|\bwho\b|\bwhose\b',
    r'多少|几个|数量|\bhow many\b|\bhow much\b|\bnumber\b',
    r'喜欢|爱好|偏好|兴趣|\blike[sd]?\b|\bprefer|\bhobb|\binterest',
    r'关系|朋友|家人|父|母|兄|姐|弟|妹|同事|\bfriend|\bfamily\b|\brelationship|\bparent|\bcolleague',
    r'职业|工作|公司|学习|学校|大学|专业|\bwork|\bjob\b|\bschool\b|\buniversity\b|\bcareer\b|\bstud',
    r'计划|打算|将来|未来|目标|\bplan|\bfuture\b|\bgoal',
    r'过去|曾经|之前|以前|上次|\bpast\b|\bbefore\b|\bprevious|\blast\b',
    r'现在|最近|目前|最新|\brecent|\bcurrent|\blatest\b|\bnow\b',
    r'不|没|没有|避免|讨厌|\bnot\b|\bnever\b|\bavoid|\bdislike',
    r'比较|区别|不同|相同|变化|改变|\bcompar|\bdiffer|\bchange',
    r'哪些|总结|概括|所有|分别|\bwhich\b|\blist\b|\bsummar|\ball\b',
    r'事件|经历|发生|活动|\bevent|\bexperience|\bhappen|\bactivity',
))

# Existing pre vector (82), intent (16), calibrated winner features (36),
# student winner/runner-up differences (36), and disagreement statistics (20).
PRE_V2_COUNT=190
POST_V2_COUNT=PRE_V2_COUNT+36+20

def _orders(row,scorer):
    from .adaptive_experts import scorer_features,score_order
    calibrated=row.get('_calibrated_scores')
    if calibrated is None:
        calibrated=scorer.predict(scorer_features(row,0,{}))
        row['_calibrated_scores']=calibrated
    return np.asarray(calibrated),score_order(row,row['student']),score_order(row,calibrated)

def pre_features_v2(row,scorer):
    from .adaptive_experts import pre_features
    cached=row.get('_route_pre_v2')
    if cached is not None:return cached
    x=np.asarray(row['features']);s=np.asarray(row['student']);c,so,co=_orders(row,scorer)
    indices=row['indices'];plain={i:p for p,i in enumerate(row['plain'])};sr={j:p for p,j in enumerate(so)};cr={j:p for p,j in enumerate(co)}
    extra=[float(c[co[0]]),float(c[co[0]]-c[co[min(1,len(co)-1)]]),float(c[co[0]]-c[co[min(9,len(co)-1)]]),float(c.std()),
           float(co[0]==so[0]),1/(1+sr[co[0]]),1/(1+cr[so[0]]),
           len(set(co[:3])&set(so[:3]))/3,len(set(co[:10])&set(so[:10]))/10,
           1/(1+plain[indices[co[0]]]) if indices[co[0]] in plain else 0.,
           1/(1+plain[indices[so[0]]]) if indices[so[0]] in plain else 0.,
           float(s[so[0]]-s[so[min(1,len(so)-1)]]),float(s[so[0]]-s[co[0]]),float(c[co[0]]-c[so[0]]),
           float(np.corrcoef(s,c)[0,1]) if s.std()>1e-8 and c.std()>1e-8 else 0.,
           min(len(row.get('query',''))/300,1.),float(x[so[0],31:35].sum()),float(x[co[0],31:35].sum()),
           float(x[so[0],30]),float(x[co[0],30])]
    result=np.concatenate([pre_features(row),[float(p.search(row.get('query','')) is not None) for p in _INTENTS],
        x[co[0]],x[so[0]]-x[so[min(1,len(so)-1)]],extra])
    if result.shape!=(PRE_V2_COUNT,) or not np.isfinite(result).all():raise ValueError('invalid observable router features')
    row['_route_pre_v2']=result
    return result

def post_features_v2(row,scorer,pair_scores):
    from .adaptive_experts import probe_order
    c,so,co=_orders(row,scorer);s=np.asarray(row['student']);x=np.asarray(row['features']);pos={i:j for j,i in enumerate(row['indices'])}
    probes=probe_order(row)[:8];order=sorted(probes,key=lambda i:(-pair_scores[i],i));top=pos[order[0]]
    probs=np.asarray([pair_scores[i] for i in order]);sp={j:p for p,j in enumerate(so)};cp={j:p for p,j in enumerate(co)}
    bests=row['indices'][so[0]];bestc=row['indices'][co[0]];local={i:p for p,i in enumerate(order)}
    extra=[float(probs[0]),float(probs[0]-probs[min(1,len(probs)-1)]),float(probs.mean()),float(probs.std()),
           float(top==so[0]),float(top==co[0]),1/(1+sp[top]),1/(1+cp[top]),
           float(bests in local),float(bestc in local),float(pair_scores[bests]) if bests in local else 0.,
           float(pair_scores[bestc]) if bestc in local else 0.,1/(1+local[bests]) if bests in local else 0.,
           1/(1+local[bestc]) if bestc in local else 0.,
           len({pos[i] for i in order[:3]}&set(so[:3]))/3,len({pos[i] for i in order[:3]}&set(co[:3]))/3,
           float(s[so[0]]-s[top]),float(c[co[0]]-c[top]),float((probs>.5).mean()),float((probs>.9).mean())]
    result=np.concatenate([pre_features_v2(row,scorer),x[top],extra])
    if result.shape!=(POST_V2_COUNT,) or not np.isfinite(result).all():raise ValueError('invalid probe router features')
    return result
