"""Final paired analysis; requires complete reader and judge results in both control arms."""
import json
import math
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def get(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    questions = get(ROOT/'data/longmemeval_s_cleaned.json')
    parents = {}
    def root(key):
        parents.setdefault(key,key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key
    rows = []
    publication = ['# 旧原文换入的配对分析', '',
        'LongMemEval-S 开发集，500 题。旧原文开启组复用历史答案，关闭组和近期原文组为本轮重放，同一模型别名。', '',
        '|组别|答对 / 500|正确率|平均阅读输入词元|','|---|---:|---:|---:|']
    titles = dict(on='主动换回',off='关闭换回',recent='近期原文补齐')
    for q in questions:
        qid = q['question_id']
        family = 'q/'+qid.removesuffix('_abs')
        evidence = set()
        for sid,turns in zip(q['haystack_session_ids'], q['haystack_sessions']):
            for j,turn in enumerate(turns):
                if turn.get('has_answer'):
                    parents[root('s/'+sid)] = root(family)
                    evidence.add(f'{sid}-{j}')
        record = get(ROOT/'runs/v3-lme-4k/v3m'/f'{qid}.json')
        row = dict(qid=qid, family=family, type=q['question_type'], on=int(record['correct']), on_in=record['tokens']['reader_in'])
        for arm in ('off','recent'):
            r = get(ROOT/'runs/pagein-controls-v1'/arm/f'{qid}.json')
            assert r['qid'] == qid and r['model'] == 'deepseek-v4.1-flash'
            row[arm] = int(r['correct'])
            row[arm+'_in'] = r['reader_in']
        row['added'] = sorted(evidence & set(r['paired_page_ids']))
        rows.append(row)
    assert len(rows) == len({r['qid'] for r in rows}) == 500
    groups = defaultdict(list)
    for row in rows:
        groups[root(row['family'])].append(row)
    print('Paired questions',len(rows),'source/family clusters',len(groups))
    for arm in ('on','off','recent'):
        print(arm,'correct',sum(r[arm] for r in rows),'mean reader_in',np.mean([r[arm+'_in'] for r in rows]))
        count = sum(r[arm] for r in rows)
        publication.append(f"|{titles[arm]}|{count}|{count/len(rows):.1%}|{np.mean([r[arm+'_in'] for r in rows]):,.1f}|")
    publication += ['',f'配对单位为问题；共享标注来源会话或同题拒答变体合并为 {len(groups)} 个簇。下表区间为 10,000 次簇重抽样的百分位区间，单位为百分点。','',
                     '|开启组对照|差值|95% 区间|开启组独对|对照组独对|','|---|---:|---:|---:|---:|']
    cases = []
    estimates = {}
    for arm in ('off','recent'):
        rng = np.random.default_rng(20261127)
        clusters = np.array([(sum(r['on']-r[arm] for r in group),len(group)) for group in groups.values()])
        draws = []
        for _ in range(100):
            totals = clusters[rng.integers(len(clusters),size=(100,len(clusters)))].sum(axis=1)
            draws.extend(100*totals[:,0]/totals[:,1])
        wins = [r for r in rows if r['on'] > r[arm]]
        losses = [r for r in rows if r['on'] < r[arm]]
        print(arm,'on-only',len(wins),'control-only',len(losses),'95% paired cluster bootstrap (pp)',np.percentile(draws,[2.5,97.5]))
        n = len(wins)+len(losses)
        low,high = np.percentile(draws,[2.5,97.5])
        diff = 100*(len(wins)-len(losses))/len(rows)
        estimates[arm] = (diff,low,high)
        publication.append(f'|{titles[arm]}|{diff:+.1f}|[{low:+.1f}, {high:+.1f}]|{len(wins)}|{len(losses)}|')
        print('question-level McNemar (descriptive)',min(1,2*sum(math.comb(n,k) for k in range(min(len(wins),len(losses))+1))/2**n))
        for title,selected in [('gained',wins),('lost',losses),('added annotated turn, still wrong',[r for r in rows if r['added'] and not r['on']])]:
            print(title,[(r['qid'],r['added']) for r in selected[:3]])
            names = {'gained':'换入后答对','lost':'换入后答错','added annotated turn, still wrong':'新增标注原文但仍答错'}
            if selected:
                item = selected[0]
                cases.append(f"- {titles[arm]}对照，{names[title]}：题号 `{item['qid']}`，新增标注消息 {', '.join(item['added']) or '无'}。")
    publication += ['', '## 回查案例', '', '按数据文件顺序取每类第一例；原始答案、判分及上下文可按题号在各组运行目录查阅。','',*cases]
    target = ROOT/'reports/pagein-paired-results.md'
    target.write_text('\n'.join(publication)+'\n', encoding='utf8')
    with (ROOT/'reports/pagein-paired-results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=['qid','type','cluster','on','off','recent','on_in','off_in','recent_in','added_gold_ids'])
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k:r[k] for k in ('qid','type','on','off','recent','on_in','off_in','recent_in')},
                             'cluster':root(r['family']), 'added_gold_ids':'|'.join(r['added'])})
    draft = ROOT/'reports/主动换页与常驻台账-补充实验稿.md'
    body = draft.read_text(encoding='utf8')
    begin, end = '### 500 题配对结果', '### 逐题复核'
    if begin in body:
        left, right = body.split(begin,1)
        body = left + end + right.split(end,1)[1]
    if body.count(end) != 1:
        raise ValueError('Case-review heading missing or ambiguous')
    body = body.replace('答案增益需待配对判分齐全后报告。','')
    block = [begin,'']
    for arm in ('off','recent'):
        d,lo,hi = estimates[arm]
        block.append(f"与{titles[arm]}相比，主动换回旧原文的正确率差为 {d:+.1f} 个百分点，配对簇重抽样 95% 区间 [{lo:+.1f}, {hi:+.1f}]。")
    block += ['', '[各组答对题数、用量及独对题数](./pagein-paired-results.md) · [脱敏逐题数据](./pagein-paired-results.csv)','',end]
    temp = draft.with_suffix('.tmp')
    temp.write_text(body.replace(end,'\n'.join(block)),encoding='utf8')
    temp.replace(draft)


if __name__ == '__main__':
    main()
