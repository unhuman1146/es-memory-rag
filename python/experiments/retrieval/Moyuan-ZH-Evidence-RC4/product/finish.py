"""Apply preregistered gates, write the user report and remove this run's reproducible scratch."""
import ctypes
import json
import os
import shutil
import stat
from pathlib import Path
from support import *

def main():
    score=read(LOG/'results.json');audit=read(LOG/'audit.json');freeze=read(LOG/'frozen.json')
    replay=read(LOG/'replay-final.json');prior=read(LOG/'misses.json');pkg=read(LOG/'package.json');host=read(LOG/'service.json');reader=read(LOG/'reader-status.json')
    rows=readzip(LOG/'rankings.gz')
    assert len(rows)==audit['queries'] and sha(LOG/'rankings.gz')==read(LOG/'committed.json')['sha']
    kit,=(ROOT/'product').glob('*.zip');assert sha(kit)==pkg['zip'] and host['offline_installed'] and replay['n']==4
    gates={}
    for src in ('life','locomo','longmem'):
        d=score[src+'_undated']['delta']['pool16']
        gates[src+'_ndcg_superior']=d['ndcg_ci'][0]>0
        gates[src+'_recall_preserved']=d['recall_delta']>=-1e-12 and d['recall_ci'][0]>=-.01
    for k in ('life_undated','life_all'):
        gates[k+'_p95_under_250']=score[k]['arms']['token']['p95']<250
    gates['dates_identical']=all(score[k+'_dated']['same_rc3']==score[k+'_dated']['arms']['token']['n'] for k in ('life','locomo'))
    decision={'host':'2.4.7','stable_zh':'0.1.1','experimental':'0.1.0rc4','gates':gates,'all':all(gates.values()),'old_recovered':replay['recovered'],
       'reader_valid':reader['best_valid'],'reader_planned':reader['planned']}
    save(LOG/'decision.json',decision)
    p=freeze['policy']
    title={'life_undated':'LifeBench 长历史','locomo_undated':'LoCoMo 对话','longmem_undated':'LongMemEval-S 长对话','life_all':'LifeBench 含日期题',
           'locomo_all':'LoCoMo 含日期题','life_dated':'LifeBench 日期或分项','locomo_dated':'LoCoMo 日期或分项'}
    name={'token':'RC4','pool16':'同池固定 16 条','rc3':'RC3'}
    report=['# 墨渊 2.4.7 中文证据召回实验','','## 版本决定','',
        ('预注册的检索门槛全部通过。保留可独立复现的实验包。' if decision['all'] else '保留 2.4.7 和中文稳定扩展 0.1.1。RC4 仅供显式启用，封存数据未支持全面超过同池固定 16 条。'),
        f"本轮逐条回放了上一轮漏掉的 4 份证据，RC4 重新找回 {replay['recovered']} 份。冻结策略后，在 {len(rows)} 道新题上提交完整排序，再打开答案标注。",'',
        '## 上一轮的 4 份漏证据','','下表中的名次均按同一份证据所在的原始记录计算，前 10 名进入检索结果。最后一列是只把 RC3 中该条记录的神经分换成固定 16 条得分后的名次。','',
        '| 问题 | RC3 片段保留的证据 token | 固定 16 | RC3 | RC4 | 单条还原 |','|---|---|---:|---:|---:|---:|']
    for old,new in zip(prior['rows'],replay['rows'],strict=True):
        assert old['record_id']==new['evidence'] and old['qid']==new['id']
        ss='、'.join(f"{t['retained']}/{t['gold_tokens']}" for t in old['gold_turns'])
        report.append(f"| {new['query']} | {ss} | {new['pool16']} | {new['rc3']} | {new['rc4']} | {old['restore_only_this_score_rank']} |")
    report+=['','四份证据均进入过 RC3 的 16 条神经打分名单。两份证据被部分或完全截去。另外两份的标注发言完整保留，单独还原其神经分仍排在前十以外，其他候选的相对次序也影响最终结果。上述 4 题参与过本轮开发。','',
             '## 本轮改动','',
             '沿用 RC2 的混合召回和同一份交错候选名单。索引保存原始记录 ID。新路由按预算从长记录选择相关片段，输入同一个 Qwen3-Reranker-0.6B。每次查询只做一次指令和问题前缀的模型前向，将前缀 KV 临时供该次查询的候选批次复用。',
             f"开发集含 {freeze['dev']} 道旧题。冻结参数为记录 {p['record_tokens']} token、多人对话 {p['dialogue_tokens']} token、片段上限 {p['max_width']}、多发言覆盖比例 {p['share']:.0%}、神经排序融合权重 {p['weight']:.2f}。高置信查询减少 320 token，最低预算为 1,800。",
             f"在 4 条模型校验文本上，共享前缀打分与原生完整前向的最大概率绝对差为 {freeze['model_check']['max_probability_error']:.4f}。质量衡量使用实际运行的新打分。模型输入钩子核验了 {audit['neural_budget_verified']} 道无日期题每次前向实耗的填充后 token 总量。",'',
             '## 新封存集','',
             'LifeBench 使用至少 1,000 条可见记录的中文历史，逐题执行人物和时间授权，排除过往中英文成对问题。LoCoMo 使用 10 段既有中文对话的新问题，旧封存题及其标注过的发言均已排除。LongMemEval-S 另取 48 份本轮首次评测的中文历史，每份一题，文档单位为会话，按提问的分钟过滤未来记录，使用不含标注线索的文档 ID。',
             '48 份外部历史中，原清单有一份给不同内容重复使用同一会话 ID，宿主在建库时拒绝了它。在新标注开封前按相同抽样顺序顺延补入一份，另 47 份的题目和全文逐项相同。原清单、补样依据和最终清单均随日志保存。策略和全部比较指标沿用原冻结值。',
             '公开中文译本见 [中文记忆评测数据](https://huggingface.co/datasets/justis-xu/memory-eval-zh/tree/e209267490c686980b29c1bd9571a01edcde1877)。最终样本及源文件摘要见 logs/local-split.json 和 logs/external-v2/external-split.json。','',
             '| 场景 | 方案 | 题数 | nDCG@10 | 证据 Recall@10 | 中位 ms | P95 ms | 平均物理 token |','|---|---|---:|---:|---:|---:|---:|---:|']
    for k,t in title.items():
        for arm,s in score[k]['arms'].items():
            report.append(f"| {t} | {name[arm]} | {s['n']} | {s['ndcg']:.4f} | {s['recall']:.4f} | {s['median']:.1f} | {s['p95']:.1f} | {s['tokens']:.0f} |")
    dynamic=[r for r in rows if r['kind']=='undated']
    report+=['',f"无日期题中，RC4 有 {sum(r['token']['pairs']==16 for r in dynamic)}/{len(dynamic)} 道实际给 16 个候选打了神经分。此轮动态调整的是片段长度和实际输入 token。"]
    large=score['life_undated'];a=large['arms']
    report.append(f"LifeBench 长历史每题可见 {large['visible'][0]}–{large['visible'][1]} 条。RC4 实耗平均 {a['token']['tokens']:.0f} token，低于 RC3 的 {a['rc3']['tokens']:.0f}，但 P95 从 {a['rc3']['p95']:.1f} 升到 {a['token']['p95']:.1f} ms。仅按 token 数无法预测这条实现的尾延迟。")
    report+=['','同池固定 16 条使用同一模型、相同的候选顺序和查询可见范围，按原基线的记录表示打分。日期或分项题两版沿用同一时间线路线，单列核对。','',
             '## 和同池固定 16 条的逐题对照','','| 无日期场景 | 净 nDCG 及 95% 区间 | 净 Recall 及 95% 区间 | 新增 / 漏失证据条数 | 排序胜 / 平 / 负题数 | P95 差及区间（ms） |','|---|---|---|---|---|---|']
    for src in ('life','locomo','longmem'):
        k=src+'_undated';d=score[k]['delta']['pool16'];m=audit['movements'][k]['pool16']
        def interval(key,precision=4):
            lo,hi=d[key+'_ci'];return f"{d[key+'_delta']:+.{precision}f} [{lo:+.{precision}f}, {hi:+.{precision}f}]"
        report.append(f"| {title[k]} | {interval('ndcg')} | {interval('recall')} | {m['gained']} / {m['lost']} | {m['better']} / {m['same']} / {m['worse']} | {interval('p95',1)} |")
    report+=['','证据增减按问题与原始证据记录配对计数；Recall 是先按题求召回再平均。按人物或对话做 5,000 次配对重采样。门槛在读取新标注前冻结，三个无日期面板都要求排序收益区间下界大于零，召回点估计持平或更好且区间下界至少为 −0.01。','',
             '## 延迟和宿主','',
             '本机 RTX 5070 Ti Laptop GPU，Qwen3-Embedding-0.6B 及 Qwen3-Reranker-0.6B。本表计时从热索引检索入口开始，覆盖查询编码、召回、取段、神经重排和设备同步。文档嵌入、索引构建、首次权重加载、数据库权限快照及回答生成在计时之外。同题各方案打散顺序，部分查询重复测时。不同评测集的 P95 单独列出。']
    for k in ('life_undated','locomo_undated','longmem_undated'):
        a=score[k]['repeat'].get('token')
        if a:report.append(f"{title[k]} 的 {a['n']} 道复测题，RC4 重复测时 P95 为 {a['p95']:.1f} ms。")
    report+=['', '七个 wheel 已在隔离目录离线安装并逐文件核验。真实 MemoryService 入口检查了个人库隔离、来源回执、删除、日期、多跳，以及四道英文委派一致性。英文质量与延迟的大规模测试不在本轮范围。','',
       f"使用 {reader['model']} 验证公开 LoCoMo 回答，计划 {reader['planned']} 个提示，实际取得 {reader['best_valid']} 个合法输出。"]
    for err in reader['errors']:report.append('服务返回 '+str(err.get('message',err.get('http','')))[:180].replace('\n',' '))
    report+=['','## 复核材料','',
       'logs/protocol.json、frozen.json、committed.json 分别记录规则、冻结策略和开标前排序摘要。logs/audit.json 独立重算全部指标、置信区间、证据增减和可见范围。logs/replay-final.json 保存四题的实际生产检索函数回放，logs/rankings.gz 保存所有查询的逐臂排名及计时。离线包及配套脚本位于 product。','']
    out=ROOT/'实验报告.md';out.write_text('\n'.join(report),encoding='utf8')
    scratch=TMP.resolve(strict=True)
    assert scratch==Path('E:/Moyuan-ZH-Evidence-RC4/scratch') and scratch.parent==ROOT
    tree=[scratch,*scratch.rglob('*')]
    assert not any(p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in tree)
    total=sum(p.stat().st_size for p in tree if p.is_file())
    shutil.rmtree(scratch)
    assert not scratch.exists()
    save(LOG/'cleanup.json',{'removed_bytes':total,'scratch_absent':True,'initial_global_lower_bound_bytes':55125550812})
    print('decision',decision,flush=True)
if __name__=='__main__':main()
