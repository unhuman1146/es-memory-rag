"""Time-aware Chinese personal memory retrieval for the verified Moyuan 2.4.7 host."""
import math
import re
from datetime import date, timedelta
from moyuan.learned_memory import _BoundBackend
from moyuan.learned_retrieval import rank, rrf
from moyuan_kag_learned import KagLearnedFactory

CLOCK = re.compile(r'^\s*[（(]提问时间\s*[:：]\s*(\d{4}-\d\d-\d\d)[）)]\s*')
DATES = re.compile(r'(?:(\d{4})年)?(1[0-2]|0?[1-9])月(?:份)?(?:(\d{1,2})[日号])?|(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)')
LIST = re.compile(r'^\s*(?:\d{1,2}[.、．)）])\s*(\S.{3,})$',re.M)
EVENT_DATE = re.compile(r'(?<!\d)(20\d\d)[年/-](1[0-2]|0?[1-9])[月/-](3[01]|[12]\d|0?[1-9])(?!\d)')
PRESETS = {'hybrid':(0,0,0),'light':(0,8,12),'balanced':(6,10,16),'deep':(8,14,20)}
def chinese(query):
    return isinstance(query,str) and len(re.findall(r'[\u3400-\u9fff]',CLOCK.sub('',query)))>=3

def query_parts(query):
    time=CLOCK.match(query)
    content=query[time.end():] if time else query
    anchor=None
    if time:
        try:anchor=date.fromisoformat(time[1])
        except ValueError:pass
    targets=set()
    for m in DATES.finditer(content):
        year,month,day,y2,m2,d2=m.groups()
        year=int(year or y2) if year or y2 else None
        if not year and anchor:
            context=content[max(0,m.start()-6):m.start()]
            year=anchor.year-(1 if '去年' in context else 0)
        month=int(month or m2);day=int(day or d2) if day or d2 else None
        if 1<=month<=12 and (not day or 1<=day<=31):
            targets.add((year,month,day))
    if not targets and anchor:
        for term,days in [('前天',2),('昨天',1),('今天',0)]:
            if term in content:
                t=anchor-timedelta(days=days);targets.add((t.year,t.month,t.day));break
        if not targets:
            if '上个月' in content or '上月' in content:
                t=anchor.replace(day=1)-timedelta(days=1);targets.add((t.year,t.month,None))
            elif '本月' in content or '这个月' in content:targets.add((anchor.year,anchor.month,None))
    return content or query,targets,LIST.findall(content)[:8]

def dated_documents(index,allowed,targets):
    if not targets:return set()
    lookup=getattr(index,'_zh_evidence_dates',None)
    if lookup is None:
        lookup={};index._zh_evidence_dates=lookup
    found=set()
    for i in allowed:
        if i not in lookup:
            lookup[i]=tuple((int(y),int(m),int(d)) for y,m,d in EVENT_DATE.findall(index.documents[i]['text'][:220]))
        if any((year is None or year==y) and month==m and (day is None or day==d)
               for y,m,d in lookup[i] for year,month,day in targets):
            found.add(i)
    return found

def candidates(index,text,vector,allowed,targets):
    dense=rank(index.vectors@vector,allowed)
    values=index.bm25.scores(text,allowed)
    words=[i for i in rank(values,allowed) if values[i]>0]
    base=rrf([dense[:256],words[:256]],weights=[.62,.38],k=14)
    matching=dated_documents(index,allowed,targets)
    if matching:
        within=rrf([[i for i in dense if i in matching][:96],[i for i in words if i in matching][:96]],
                   weights=[.6,.4],k=10)
        exact_day=all(t[2] is not None for t in targets)
        base=rrf([base[:192],within],weights=[.30 if exact_day else .56,.70 if exact_day else .44],k=7)
    agree=bool(words and dense and words[0]==dense[0])
    return base,agree

def chinese_search(index,query,*,limit=10,allowed=None,preset='balanced'):
    if preset not in PRESETS:raise ValueError('unknown Chinese preset')
    if type(limit) is not int or not 1<=limit<=index.candidate_limit:raise ValueError('invalid limit')
    allowed=list(range(len(index.documents))) if allowed is None else list(allowed)
    if any(type(i) is not int or not 0<=i<len(index.documents) for i in allowed):raise ValueError('invalid allowed document')
    if not allowed:
        index.last_trace={'route':'expert-cascade','selected':'zh_empty','reranker_pairs':0}
        return []
    text,targets,clauses=query_parts(query)
    parts=clauses if len(clauses)>=2 else [text]
    vectors=index.embedding.encode_queries(parts)
    pools=[]
    for part,v in zip(parts,vectors):
        pool,agree=candidates(index,part,v,allowed,query_parts(part)[1] if len(parts)>1 else targets)
        pools.append(pool)
    used=0
    if len(pools)>1:
        ordered=list(dict.fromkeys(i for col in zip(*(p[:limit] for p in pools)) for i in col))
        route='zh_list'
    else:
        base=pools[0]
        low,mid,high=PRESETS[preset]
        exact_day=bool(targets) and all(t[2] for t in targets)
        budget=low if agree or exact_day else high if len(text)>100 else mid
        shortlist=base[:budget]
        if shortlist:
            probabilities=index.reranker.score(text,[index.rerank_text(i,text) for i in shortlist])
            if len(probabilities)!=len(shortlist) or any(not math.isfinite(p) or not 0<=p<=1 for p in probabilities):
                raise ValueError('invalid neural probability')
            semantic=[i for _,i in sorted(zip(probabilities,shortlist),key=lambda pair:(-pair[0],pair[1]))]
            ordered=rrf([semantic,base[:max(32,limit)]],weights=[.68,.32],k=6)
        else:ordered=base
        used=len(shortlist);route=f'zh_neural_{used}' if used else 'zh_hybrid'
    index.last_trace={'route':'expert-cascade','selected':route,'reranker_pairs':used}
    return [{**index.documents[i],'score':1/(p+1),'source':'chinese-memory'} for p,i in enumerate(ordered[:limit])]

class ChineseBackend(_BoundBackend):
    def __init__(self,build,preset):
        super().__init__(build)
        self.preset=preset
    def search(self,query,*,limit=10):
        if not chinese(query):return super().search(query,limit=limit)
        if self.index is None:self.index=self._build()
        return chinese_search(self.index,query,limit=min(limit,self.index.candidate_limit),preset=self.preset)

class ChineseMemoryFactory(KagLearnedFactory):
    """The schema adapter handles complete proofs. Chinese fallback uses this retriever."""
    chinese_preset='balanced'
    def _backends(self,documents):
        previous=super()._backends(documents)['hybrid']
        if self.experts is None:
            raise ValueError('Chinese retrieval requires the 2.4.7 frozen expert host')
        self.last_backend=ChineseBackend(previous._build,self.chinese_preset)
        return {'hybrid':self.last_backend}

