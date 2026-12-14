from datetime import datetime
from env8 import *
def long_case(v):
    g='lme-'+v['question_id'];docs=[];ids={}
    def minute(d):return datetime.strptime(d[:10]+' '+d[-5:],'%Y/%m/%d %H:%M')
    for sid,history,date in zip(v['haystack_session_ids'],v['haystack_sessions'],v['haystack_dates'],strict=True):
        if minute(date)>minute(v['question_date']):continue
        body='\n'.join(t['role']+'：'+t['content'] for t in history if isinstance(t.get('content'),str) and t['content'].strip())
        if not body:continue
        k=digest(g+'@'+sid)[:32];ids[sid]=k
        docs.append(dict(id=k,text=date+'\n'+body,metadata=dict(owner=g,session=k,speaker='user/assistant',thread=g,turn=len(docs),chronological=True)))
    q={'id':g,'group':g,'source':'longmem','kind':'undated','query':v['question'],'cutoff':len(docs)}
    return docs,q,[ids[k] for k in v['answer_session_ids']]
def targets():
    r7=readzip(RC7/'logs/rankings.gz');g7=readzip(RC7/'logs/gold.gz')
    a=[(r['id'],r['evidence']) for r in read(RC7/'logs/rank-gap-replay.json') if r['source']=='life' and r['rc7_rank'] is None]
    b=[(r['id'],e) for r in r7 if r['source']=='longmem' for e in set(r['pool16']['ids'])&set(g7[r['id']])-set(r['token']['ids'])]
    assert len(a)==2 and len(b)==1
    return dict(a+b)

