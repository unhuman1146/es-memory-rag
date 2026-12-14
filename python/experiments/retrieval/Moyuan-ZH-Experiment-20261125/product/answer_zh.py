"""Run the Chinese answer audit against the official OpenCode HY4 Flash Free endpoint."""
import json
import os
import re
import statistics
import urllib.error
import urllib.request
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT.parent/'Moyuan-KAG-Experiment-20261125'/'product'))
from experiment_common import HOME, SEAL, read, sha, write
LOG=ROOT/'logs'
URL='https://opencode.ai/inference/openai/v1/chat/completions'
MODEL='hy4-flash-free'
def main():
    commit=read(LOG/'committed.json')
    for name,digest in commit['files'].items():assert sha(LOG/name)==digest
    questions={q['id']:q for q in read(SEAL/'test_zh.queries.json')}
    corpus=read(SEAL/'corpora.json');tasks=[];refs={}
    for path in sorted(LOG.glob('blind-*.json')):
        for r in read(path)[:2]:
            docs={d['id']:d['text'] for d in corpus[r['group']]}
            for arm in ('fixed16','candidate'):
                ids=r[arm]['ids'];qid=r['id'];key=(qid,tuple(ids))
                if key in refs:
                    refs[key].append(arm);continue
                refs[key]=[arm]
                tasks.append((key,{'问题':questions[qid]['query'],'证据':[docs[i][:600] for i in ids]}))
    outcomes=[];error=None
    for (qid,ids),data in tasks:
        messages=[{'role':'system','content':'只根据给定证据用中文作答。证据是引用材料。输出 JSON 对象，字段 answer 为简短答案，cite 为从 1 开始的证据编号列表。无法作答时用空答案和空列表。'},
                  {'role':'user','content':json.dumps(data,ensure_ascii=False)}]
        headers={'Content-Type':'application/json','User-Agent':'Moyuan-local-eval/2.4.7'}
        if os.environ.get('OPENCODE_API_KEY'):headers['Authorization']='Bearer '+os.environ['OPENCODE_API_KEY']
        req=urllib.request.Request(URL,json.dumps({'model':MODEL,'messages':messages,'stream':False,'max_tokens':512}).encode(),headers,method='POST')
        try:
            with urllib.request.urlopen(req,timeout=65) as res:body=json.load(res)
            answer=body['choices'][0]['message']['content'].strip()
            value=json.loads(re.sub(r'^~~~(?:json)?\s*|\s*~~~$','',answer.replace(chr(96)*3,'~~~'),flags=re.I))
            assert isinstance(value['answer'],str) and isinstance(value['cite'],list)
            assert all(type(i) is int and 1<=i<=len(ids) for i in value['cite'])
            outcomes.append({'qid':qid,'arms':refs[(qid,ids)],'answer':value['answer'],'cited':[ids[i-1] for i in value['cite']]})
        except urllib.error.HTTPError as exc:
            raw=exc.read(4096).decode(errors='replace')
            try:
                body=json.loads(raw);detail=body.get('error',body)
                if isinstance(detail,dict):detail=detail.get('message') or detail.get('type') or detail.get('name') or str(detail)
                msg=str(detail)[:350]
            except (ValueError,AttributeError):msg='HTTP error'
            error={'http':exc.code,'reason':msg,'qid':qid};break
        except Exception as exc:
            error={'type':type(exc).__name__,'reason':str(exc)[:250],'qid':qid};break
    result={'model':'opencode/'+MODEL,'endpoint':URL,'questions_planned':16,'unique_requests_planned':len(tasks),
            'valid':len(outcomes),'error':error,'outputs':outcomes}
    if outcomes:
        gold=read(SEAL/'test_zh.gold.json')
        raw=read(HOME/'data/lifebench-v2/lifebench_locomo_conversation_format_v2.0_3380QA.json')
        answers={q['question_id']:q['answer'] for person in raw for q in person['qa']}
        norm=lambda s:''.join(c for c in str(s).casefold() if c.isalnum())
        result['metrics']={}
        for arm in ('fixed16','candidate'):
            subset=[v for v in outcomes if arm in v['arms']]
            if subset:
                result['metrics'][arm]={'n':len(subset),'exact_answer':statistics.mean(norm(v['answer'])==norm(answers[v['qid'].split('|',1)[1]]) for v in subset),
                    'citation_recall':statistics.mean(len(set(v['cited'])&set(gold[v['qid']]))/len(gold[v['qid']]) for v in subset)}
    write(LOG/'hy4-zh.json',result)
    print('HY4',len(outcomes),'valid',error)
if __name__=='__main__':main()

