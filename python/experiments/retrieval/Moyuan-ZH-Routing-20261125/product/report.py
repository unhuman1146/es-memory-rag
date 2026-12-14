"""Render a reusable report and remove only this run's verified scratch after all checks."""
import json
from pathlib import Path
import shutil
import statistics
from shared_eval import ROOT,LOG,TMP,read,write,sha
def main():
    base=read(LOG/'result.json');adv=read(LOG/'adaptive-result.json');split=read(LOG/'split.json')
    d=read(LOG/'diagnosis.json');rep=read(LOG/'miss-replay.json');ans=read(LOG/'reader.json')
    service=read(LOG/'service.json');pkg=read(LOG/'package.json')
    assert all(read(LOG/x)['metrics_recomputed'] for x in ('audit.json','adaptive-audit.json')) and service['owner_scope_and_erasure']
    assert pkg['offline_install'] and sha(next((ROOT/'product').glob('*.zip')))==pkg['kit']
    f=read(LOG/'adaptive-frozen.json')['policy'];r=adv['fresh_undated'];lat=adv['life_all']['arms']['candidate']
    date=adv['date_reg']['arms'];fd=adv.get('fresh_dated',{}).get('arms')
    gates={'无日期超过稳定版':r['delta']['previous']['ci95'][0]>0,'无日期超过固定16':r['delta']['fixed16']['ci95'][0]>0,
           '原日期排序与召回保持':date['candidate']['ndcg']>=date['previous']['ndcg']-.005 and date['candidate']['recall']>=date['previous']['recall']-.01,
           '个人记录中位耗时不超过80毫秒':lat['median']<=80,'个人记录P95不超过250毫秒':lat['p95']<=250,
           '取得两路完整回答及空证据拒答结果':ans['valid']==ans['planned_requests'] and ans['valid']>0}
    decision={'gates':gates,'host':'2.4.7','default':'stable 0.1.1','candidate':'optional research','metrics_only':not bool(ans['valid'])}
    if (LOG/'decision.json').exists():assert read(LOG/'decision.json')==decision
    else:write(LOG/'decision.json',decision)
    lines=['# 墨渊 2.4.7 中文无日期检索实验','',
        f'研究候选保留稳定中文扩展 0.1.1 和宿主 2.4.7。新库显式选择个人时间线路径后，日期和枚举题使用日期与分项召回。无日期题的开发集选择为 {f["feature"]} ≤ {f["threshold"]} 走 {f["left"]}，其余走 {f["right"]}。visible 表示当前查询获准检索的记录数。direct 为混合召回，neural16 为一次批量前向的 16 条神经打分。只有同一会话内、当前授权且相邻的记录可以得到相邻轮次加权。数据未提供会话标识时跳过这项加权。','',
        '## 漏证据定位','',
        f'上一轮无日期题中的 12 道漏证据题均已重放。原前十完全复现 {sum(x["top10_reproduced"] for x in d)} / 12。九题的第一条标注证据在混合召回第 11–50 位，另外三题位于第 85、116、138 位。原专家候选池覆盖了 {sum(x["expert_candidate_hit"] for x in d)} / 12 题的至少一条证据。实际安装的新候选将 {rep["recovered"]} / 12 题的证据带回前十。该组用于诊断，不能替代盲测。','',
        '## 人物、会话与封存','',
        f'使用 TimlMemBench 中文发布的合成会话。先按公开问题类型、同线程且不晚于问题窗口结束、至少 10 条可见记录、有可映射标注证据筛选。模型只获得原始轮次的说话人、日期和正文。开发人物与盲测人物互斥。官方 holdout 过滤后仅 {split["counts"]["blind"]} 题、{len(split["worlds"]["blind"])} 个世界。另从作者 train 划分固定抽取本轮从未用于拟合的 {len(split["worlds"]["transfer"])} 个世界、{split["counts"]["transfer"]} 题作迁移盲测。两部分分别计分，合并结果是本地实验指标。上游预训练是否见过公开数据未知。','',
        f'开发使用 LifeBench 两个开发人物和 TimlMemBench 的独立开发世界，本轮无日期开发实际使用 {read(LOG/"adaptive-frozen.json")["dev_n"]} 题。第一种按问法选路的冻结结果为 {pkg["selection"]}；第二种预算与邻近证据策略在第一轮盲测答案开封前另行冻结，仅用开发表现选定。补充 LifeBench 48 道日期或分项题、48 道无日期题来自以往人物，但排除了以前评测所用的全部题号。','',
        '## 质量与延迟','',
        '表格内的 nDCG@10 衡量正确证据的位置，Recall@10 衡量前十覆盖的标注证据比例。延迟包括问题编码、候选召回、排序、GPU 同步。使用本地 Qwen3-Embedding-0.6B 和 Qwen3-Reranker-0.6B。建库、候选授权快照、服务端会话标签关联、模型冷启动及回答生成均在计时范围外。宿主实际可检索的记忆数量还受 max_documents 配置约束。第二次运行对预先哈希抽取的约四分之一问题现场重测固定 16 条，其余固定基线及稳定版延迟取自第一轮，时延会随硬件负载变化。','',
        '| 语料 / 问题 | 路线 | 题数 | nDCG@10 | Recall@10 | 中位 ms | P95 ms | 平均神经打分数 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for scope,label in [('fresh_undated','新世界无日期'),('fresh_dated','新世界带日期或分项'),('blind','仅官方留出'),('transfer','额外留出世界'),('undated_reg','LifeBench 无日期'),('date_reg','LifeBench 日期或分项'),('life_all','LifeBench 混合')]:
        if scope not in adv:continue
        for arm,title in [('previous','稳定时间线'),('fixed16','固定 16'),('candidate','新自适应')]:
            x=adv[scope]['arms'][arm]
            lines.append(f'| {label} | {title} | {x["n"]} | {x["ndcg"]:.4f} | {x["recall"]:.4f} | {x["median"]:.1f} | {x["p95"]:.1f} | {x["pairs"]:.2f} |')
    first=base['fresh_undated']['arms']['candidate'];firstlife=base['life_all']['arms']['candidate']
    lines+=['',f'第一条候选走 moyuan_route3.from_config，日期沿用快速召回，无日期全部走固定 16。新世界无日期题 nDCG {first["ndcg"]:.4f}、中位 {first["median"]:.1f} ms；LifeBench 的 96 道混合回归题 nDCG {firstlife["ndcg"]:.4f}、中位 {firstlife["median"]:.1f} ms、P95 {firstlife["p95"]:.1f} ms。上表的新自适应使用 moyuan_adaptive_zh 的排序实现，实际宿主入口为 moyuan_session_router.from_config。它从当前所有者已处理的人类消息中读取宿主写入的会话标识，保留已有来源与修订；缺失会话标签的旧记录继续参与普通检索，跳过相邻扩展。']
    lines+=['','新世界无日期题按世界成组重采样 10,000 次。']
    for key,title in [('previous','稳定时间线'),('fixed16','固定 16')]:
        x=r['delta'][key];lines.append(f'- 相对{title}的 nDCG 差 {x["delta"]:+.4f}，95% 区间 [{x["ci95"][0]:+.4f}, {x["ci95"][1]:+.4f}]。')
    pair=adv['paired_timing']
    records=read(LOG/'adaptive-rankings.json')
    freshsizes=[z['permitted'] for z in records if z['source'] in ('blind','transfer') and z['kind']!='dated']
    lifesizes=[z['permitted'] for z in records if z['source']=='undated_reg']
    lines+=['',f'归一化后，200 道新世界问题均不重复，与开发问题的重合数为零。新世界无日期题的可见候选规模为 {min(freshsizes)}–{max(freshsizes)}，其中 {sum(n>512 for n in freshsizes)} 题超过 512 条；LifeBench 无日期回归为 {min(lifesizes)}–{max(lifesizes)}，有 {sum(n>512 for n in lifesizes)} 题超过 512 条。两种语料的任务与规模均有差异，阈值的跨域泛化仍需更多语料验证。']
    lines+=['',f'另行实跑的 {len(pair)} 个固定 16 条控制题中，两轮排序完全相同 {sum(x["same_fixed"] for x in pair)} 个。该子集固定 16 和新路由的中位耗时分别为 {statistics.median(x["fixed_ms"] for x in pair):.1f} 和 {statistics.median(x["new_ms"] for x in pair):.1f} ms。',
            '','## 回答与交付','',
            f'HY4 的实际提供方为 opencode/hy4-flash-free。计划 {ans["planned_worlds"]} 个合成世界、{ans["planned_requests"]} 个证据输入，发起 {ans["attempted"]} 次，收到 {ans["valid"]} 份有效结构化回答。']
    if ans['error']:lines.append(f'服务状态为 {ans["error"]}。')
    if not ans['valid']:lines.append('回答准确率、模型引用与拒答表现仍待验证。额度可用后可运行 product/reader.py，仅使用封存的排名和哈希一致的公开输入。')
    else:lines.append(f'回答与引用统计为 {ans.get("metrics",{})}。答案精确匹配可能低估同义表达。')
    lines+=['','逐项门槛如下。','']+['- '+name+'：'+('通过' if ok else '未通过') for name,ok in gates.items()]
    lines+=['',f'安装包包含 4 个 wheel，空目标离线安装已核验，Qwen 权重和原专家策略沿用本机资产。实际 MemoryService 验证了中英文检索、来源修订、所有者隔离、遗忘、原 KAG 两跳回执。英文小规模回归 {service["english_equal"]} / {service["english_equal"]} 排序相同。默认库和群聊直接使用原工厂，另实跑 {service["public_chinese_group_regressions_exact"]} 个历史公开中文群聊问题，前十排序均与同机现跑的稳定版一致，与旧存档完全一致 {service["matches_archived_group_rankings"]} 个。','',
        '题号、选择规则、预测、分组置信区间和环境检查位于 logs。外部数据按固定提交读取，临时语料与模型中间文件在复核后清除。','',
        '[TimlMemBench 发布源](https://github.com/lyirs/TimlMemBench/tree/447b195344a2feaf995176446379e60632831f94) · [LifeBench v2](https://huggingface.co/datasets/C1754955896/Lifebenchv2.0) · [OpenCode 模型表](https://opencode.ai/docs/console/models/)','']
    lines+=['## 12 道诊断题的逐题回放','','| 原题号 | 原融合池最佳位置 | 新候选前十最佳位置 | 实际路线 |','|---|---:|---:|---|']
    for row in rep['rows']:
        place=row['after_position'] if row['after_position'] is not None else '未命中'
        lines.append(f'| {row["id"].split("|")[-1]} | {row["before_position"]} | {place} | {row["after_route"]} |')
    lines.append('')
    (ROOT/'实验报告.md').write_text('\n'.join(lines),encoding='utf8')
    actual=ROOT.resolve();assert actual==Path('E:/Moyuan-ZH-Routing-20261125').resolve() and TMP.resolve().parent==actual and TMP.name=='scratch'
    assert TMP.exists() and not TMP.is_symlink() and not any(p.stat(follow_symlinks=False).st_file_attributes&1024 for p in TMP.rglob('*'))
    files=[p for p in TMP.rglob('*') if p.is_file()];size=sum(p.stat().st_size for p in files)
    shutil.rmtree(TMP);assert not TMP.exists()
    write(LOG/'cleanup.json',{'scratch_removed':True,'removed_files':len(files),'removed_bytes':size,'vectors':'RAM','remote_source':'streamed into RAM'})
    manifest={p.relative_to(ROOT).as_posix():sha(p) for p in ROOT.rglob('*') if p.is_file()}
    write(ROOT/'SHA256SUMS.json',manifest);assert all(sha(ROOT/k)==v for k,v in manifest.items())
    print(len(manifest),sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()))
if __name__=='__main__':main()

