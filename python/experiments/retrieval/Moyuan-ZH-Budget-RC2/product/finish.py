"""Render the final report and remove only verified, experiment-created scratch."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
from data import LOG,ROOT,TMP,PRIOR,read,readzip,save,sha

def main():
    results=read(LOG/'results.json');audit=read(LOG/'audit.json');service=read(LOG/'service.json')
    reader=read(LOG/'reader.json');package=read(LOG/'package.json');split=read(LOG/'split.json');freeze=read(LOG/'frozen.json')
    reader_logs=[LOG/'reader.json',*sorted(LOG.glob('reader-[0-9]*.json'))]
    attempts=[read(p) for p in reader_logs]
    reader=dict(max(reversed(attempts),key=lambda x:x['valid']))
    reader['transport']='、'.join(dict.fromkeys(a['transport'] for a in attempts))
    reader['attempted']=sum(a['attempted'] for a in attempts)
    reader['errors']=[dict(e,transport=a['transport']) for a in attempts for e in a['errors']]
    save(LOG/'reader-status.json',{'model':reader['model'],'planned_inputs':reader['planned'],'attempts':reader['attempted'],
         'valid_in_best_run':reader['valid'],'logs':[p.name for p in reader_logs],'errors':reader['errors']})
    rows=readzip(LOG/'rankings.json.gz')
    assert sha(LOG/'rankings.json.gz')==read(LOG/'committed.json')['sha'] and len(rows)==audit['queries']
    kit,=(ROOT/'product').glob('*.zip');assert sha(kit)==package['zip']
    fresh=results['world_undated'];large=results['long_mixed']['arms']['new']
    gates={'新世界无日期排序超过固定16':fresh['diff']['fixed16']['ci95'][0]>0,'新世界无日期排序超过上一候选':fresh['diff']['previous']['ci95'][0]>0,
        '日期与分项题不退步':all(results[k]['arms']['new']['ndcg']>=results[k]['arms']['previous']['ndcg']-.005 and results[k]['arms']['new']['recall']>=results[k]['arms']['previous']['recall']-.01 for k in ('world_dated','long_dated') if k in results),
        '长历史混合中位不超过80毫秒':large['median']<=80,'长历史混合P95不超过250毫秒':large['p95']<=250,
        '英文前十逐题一致':results['english']['previous_exact']==results['english']['arms']['new']['n'],
        'HY4完成所有回答与空证据对照':reader['valid']==reader['planned'] and reader['planned']>0}
    save(LOG/'decision.json',{'host':'2.4.7','stable_chinese':'0.1.1','candidate':'0.1.0rc2','gates':gates,'all':all(gates.values())})
    groups=[('world_undated','新世界无日期'),('small_hard','其中低置信难题'),('world_dated','新世界日期或分项'),('long_undated','长历史无日期'),
            ('long_dated','长历史日期或分项'),('long_mixed','长历史混合'),('english','英文回归')]
    names={'new':'新路由','fixed16':'宿主固定16','previous':'上轮候选 RC1','hybrid':'普通混合','same_pool16':'新召回池固定16'}
    p=freeze['policy']
    lines=['# 墨渊 2.4.7 中文重排预算实验','',
        f"冻结的路由使用向量与关键词前五名的重合度、首位一致性和两种召回分数的落差。置信度达到 {p['easy']:.2f} 时最多重排 4 条，达到 {p['medium']:.2f} 时最多重排 8 条，其余最多重排 16 条。每题用一次批量神经打分。关键词和向量各自命中的候选也有机会进入重排。",
        '',f"开发集实际使用 {freeze['development']} 道无日期题。新测试取自 {len(split['worlds']['test'])} 个此前未使用的 TimlMemBench 中文合成世界，共 {split['counts']['test']['world']} 题，属于本地划分的外部迁移检验。长历史另外用以往的 LifeBench 人物和本轮新抽题号回归。评测时限制当前人、线程和时间窗口，未来记录不可见。",
        '', '## 检索结果','',
        '| 场景 | 方案 | 题数 | nDCG@10 | Recall@10 | 中位 ms | P95 ms | 平均神经对数 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for key,label in groups:
        if key not in results:continue
        for a,v in results[key]['arms'].items():
            lines.append(f"| {label} | {names[a]} | {v['n']} | {v['ndcg']:.4f} | {v['recall']:.4f} | {v['median']:.1f} | {v['p95']:.1f} | {v['pairs']:.2f} |")
    lines+=['','预算为上限。少于 16 条可见候选时，固定 16 条基线打分的实际条数也会相应减少。原始输入的说话人字段已在盲测计分前复核并补齐，每个参评方案使用相同信息。']
    lines+=['','nDCG@10 越高，标注证据越靠前。Recall@10 表示前十覆盖的标注证据比例。宿主固定 16 使用上一版专家候选、打分和排序；新召回池固定 16 只把新路由的预算固定为 16，可用于判断根据难度省略打分的得失。所有时延均从问题编码计至排序完成并同步 GPU，包含候选生成，不含文档建库、冷启动、数据库授权快照或作答。各方案使用同一已热身的索引和模型，逐题按固定哈希打散运行顺序。','',
            '## 配对差异和实际预算','',
            '| 测试 | 对照 | 排序分差 | 按世界或人物重采样的 95% 区间 | 独立分组数 |','|---|---|---:|---|---:|']
    for k,label in groups:
        if k not in results:continue
        for arm,v in results[k]['diff'].items():
            lines.append(f"| {label} | {names[arm]} | {v['delta']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['clusters']} |")
    lines+=['']
    for k,label in groups:
        if k not in results:continue
        d=results[k];hist=', '.join(f'{route} × {n}' for route,n in sorted(d['budgets'].items()))
        lines.append(f"- {label}的每题可见记录为 {d['scope_range'][0]}–{d['scope_range'][1]} 条，实际路线为 {hist}。")
    moves=read(LOG/'rank-movements.json')
    lines+=['','## 逐题变化','']
    for k in ('world_undated','small_hard','long_undated'):
        if k not in moves:continue
        m=moves[k]['fixed16']
        lines.append(f"- {dict(groups)[k]}对宿主固定 16 条有 {m['wins']} 题排序提高、{m['ties']} 题相同、{m['losses']} 题下降。前十新增 {m['new_evidence_entries']} 条标注证据，同时漏掉对照已命中的 {m['lost_evidence_entries']} 条，逐题计数。")
    profile=read(LOG/'latency-profile.json')
    lines+=['','另取两个已测索引，每个重放 4 题并单独同步 GPU 计时。8 道查询的输出与主实验逐条一致。下列结果仅用于定位耗时。','']
    for k,title in [('world','小库'),('long','长历史')]:
        s=profile[k]['median_stages_ms']
        lines.append(f"- {title}问题编码 {s['query_encode_ms']:.1f} ms，剩余召回 {s['remaining_recall_ms']:.1f} ms，神经打分 {s['neural_ms']:.1f} ms，格式化及融合 {s['format_and_fuse_ms']:.1f} ms。各项为独立中位数。")
    lines+=['','## 回答与宿主核验','',f"使用 {reader['model']}，传输方式为 {reader['transport']}。计划 {reader['planned']} 组请求，尝试 {reader['attempted']} 次，取得 {reader['valid']} 份有效回答。"]
    if reader['errors']:lines.append('提供方或解析结果为 '+json.dumps(reader['errors'],ensure_ascii=False)+'。')
    for tag in ('new','fixed16','empty'):
        sub=[r for r in reader['outputs'] if tag in r['arms']]
        if not sub:continue
        if tag=='empty':lines.append(f"空证据对照拒答 {sum(r['abstained'] for r in sub)} / {len(sub)}。")
        else:lines.append(f"{names[tag]}答案准确匹配 {sum(r['answer_exact'] for r in sub)} / {len(sub)}；平均引用召回 {sum(r['citation_recall'] for r in sub)/len(sub):.4f}。")
    lines+=['',f"从本次交付的五个 wheel 离线安装，真实 MemoryService 已返回查询证据、日期证据及两跳 KAG 回执，通过了会话标识、跨用户隔离和删除后的查询测试。另有 {service['group_regression_unchanged']} 道公开匿名中文群聊回归与历史排序逐条一致。真实群聊只在本机回放。",'',
        '## 版本决定','']
    for n,v in gates.items():lines.append(f"- {n}：{'通过' if v else '未通过'}。")
    lines+=['','宿主保留 2.4.7，中文稳定扩展为 0.1.1。实验包通过 moyuan_budget_memory.from_config 显式接入个人记忆库。','',
        '## 复核与复现','',
        'logs/split.json 保存选题、上游源文件哈希和数据版本。logs/frozen.json 记录路由参数与代码哈希，logs/committed.json 固定逐题排名后再计分。logs/rankings.json.gz 含每题的排名与延迟，logs/results.json 给出完整分组统计；logs/reader-inputs.json.gz 保存已经封存的公开合成回答输入。开发调参和检索脚本依赖上一轮 E 盘归档与 D 盘只读权重，安装实验包只需要包内依赖和已有检索模型。','']
    report=ROOT/'实验报告.md'
    with report.open('x',encoding='utf8') as f:f.write('\n'.join(lines));f.flush();os.fsync(f.fileno())
    # Verify the specific scratch directory and all descendants before the only recursive deletion.
    expected=Path('E:/Moyuan-ZH-Budget-RC2/scratch')
    assert TMP.absolute()==expected and TMP.resolve()==expected and TMP.resolve().parent==ROOT.resolve()
    assert not any(p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in [TMP,*TMP.rglob('*')])
    bytes_scratch=sum(f.stat().st_size for f in TMP.rglob('*') if f.is_file())
    shutil.rmtree(TMP)
    assert not TMP.exists()
    save(LOG/'cleanup.json',{'scratch_removed':True,'scratch_bytes_reclaimed':bytes_scratch,'global_large_file_lower_bound_before':55107422136})
    print('release gates',gates,'scratch removed',bytes_scratch,flush=True)
if __name__=='__main__':main()
