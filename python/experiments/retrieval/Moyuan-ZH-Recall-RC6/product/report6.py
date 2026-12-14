"""Summarize the preregistered comparison and reclaim only RC6 scratch data."""
import shutil,stat
from env6 import *
def main():
    score=read(LOG/'results.json');audit=read(LOG/'audit.json');lock=read(LOG/'locked.json');fit=read(LOG/'fitted.json');split=read(LOG/'split.json')
    diag=read(LOG/'diagnosis.json');replay={r['evidence']:r for r in read(LOG/'life-replay.json')};named=read(LOG/'named-replay.json')
    reader=read(LOG/'reader-status.json');package=read(LOG/'package.json');host=read(LOG/'service.json');kernel=read(LOG/'kernel.json')
    kit,=(ROOT/'product').glob('*.zip');assert sha(kit)==package['zip'] and host['offline_installed']
    gates={'old_eight':lock['old_life']==8,'old_locomo':all(r['rc6']==r['rc5']<=10 for r in named),
           'old_longmem':lock['identical_old_lme']==64 and lock['old_lme']['rc6'][1]>lock['old_lme']['fixed'][1]}
    for src in ('life','locomo','longmem','timl'):
        d=score[src+'_undated']['delta']['pool16']
        gates[src+'_ndcg']=d['ndcg_ci'][0]>0;gates[src+'_recall']=d['recall_delta']>=-1e-12 and d['recall_ci'][0]>=-.01
    w=audit['timl_world_cluster'];gates['timl_world']=w['ndcg_ci'][0]>0 and w['recall_delta']>=-1e-12 and w['recall_ci'][0]>=-.01
    lme=score['longmem_undated'];gates['new_longmem']=lme['delta']['pool16']['recall_delta']>0 and lme['delta']['rc5']['recall_delta']>=-1e-12
    for kind in ('undated','all'):gates['life_p95_'+kind]=score['life_'+kind]['arms']['token']['p95']<250
    dates=score['life_dated'];gates['date_route']=dates['identical_previous']==dates['arms']['token']['n']
    decision={'host':'2.4.7','stable_chinese':'0.1.1','experiment':'0.1.0rc6','all':all(gates.values()),'gates':gates}
    save(LOG/'decision.json',decision)
    life=score['life_undated'];a=life['arms']['token'];b=life['arms']['pool16'];prev=life['arms']['rc5'];n=audit['n']
    report=['# 墨渊 2.4.7 中文记录召回 RC6','',
        ('全部预注册检索门槛通过，本轮以实验扩展交付。' if decision['all'] else '本轮继续锁定宿主 2.4.7 和中文稳定扩展 0.1.1，RC6 仅供显式启用。'),
        f"上一轮固定 16 条命中而 RC5 漏掉的 8 份 LifeBench 证据，RC6 在原索引实测找回 {lock['old_life']}/8。新封存集共 {n} 题。LifeBench 无日期新题 {a['n']} 道，RC6、同池固定 16 条、RC5 的 Recall@10 分别为 {a['recall']:.4f}、{b['recall']:.4f}、{prev['recall']:.4f}，对应热索引 P95 为 {a['p95']:.1f}、{b['p95']:.1f}、{prev['p95']:.1f} 毫秒。",'',
        '## 8 份旧证据逐条复盘','',
        '三种方案均按同一原始记录 ID 判定命中，前十即计入结果。片段长度为 RC5 在原神经评分时保留的原文 token 数。单条换分实验只把这一条的神经概率换成固定 16 条的值，其他候选、已评分条数和 RC5 融合权重保持原样。','',
        '| 问题 / 记录 | RC5 片段 / 原文 token | 固定 16 名次 | RC5 | 单条换分 | 只改融合权重 | RC6 | RC5 片段中可核对的内容 |','|---|---:|---:|---:|---:|---:|---:|---|']
    notes={'agent_chat372':('血脂结果 / 个人对话','选中运动和饮食建议，开头自述的检查结果落在片段外。'),
           'calendar217':('瑜伽练习 / 日程','保留户外瑜伽主题，漏掉教练、动作和上课地点。'),
           'photo222':('酒瓶照片 / 照片','日期仍在，片段止于地点开头，照片描述里的父亲与酒瓶落在片段外。'),
           'sms545':('整体健康 / 短信','保留头晕消失，截在“气”字，后续气色、排便及整体好转均被截去。'),
           'calendar169':('肌肉骨骼损伤次数 / 日程','保留拉伤冷敷主题和时间，漏掉挪锅拉伤的经过。'),
           'calendar46':('西青区房产 / 日程','保留办理登记主题，漏掉已领取不动产权证书的结果。'),
           'calendar135':('副业收入 / 日程','保留首单交付主题，未读到 800 元转账及单笔利润。'),
           'call16':('医保登记材料 / 通话','保留医保办线索。这条金标是通话记录，材料清单须结合其他记录。只恢复该条分数仍列第 11。')}
    for d in diag:
        k=d['evidence'];tag=k.split('|',1)[1].split('_',1)[1]
        desc=notes[tag]
        report.append(f"| {desc[0]} | {d['view_tokens']}/{d['raw_tokens']} | {d['fixed_rank']} | {d['rc5_rank']} | {d['swap_only_score_rank']} | {d['swap_only_weight_rank']} | {replay[k]['rc6']} | {desc[1]} |")
    report+=['','8 份证据全部进入召回池并接受了 RC5 神经评分。单条换分便有 7 份回到前十。医保办通话只改融合权重便回到第 10。数据集的标注单位是记录，片段对照用于解释排序变化。8 份记录及所属旧题均参与开发。','',
       '## 实现及回归','',
       '日期开头的结构化个人记录继续使用同一份向量与关键词混合候选池。长记录从原文选择相关片段，短记录尽量保留全文。模型先计算一次问题前缀，再把长短候选排入同批的多个位置。每条记录的 token 只看得到公共前缀及本记录的前文，位置编号从该条开头重新起算。原文与来源 ID 保留在宿主中。',
       f"策略只用上一轮 96 道 LifeBench 无日期题选择，其中 95 道走个人记录分支，另 1 道沿用点名发言线路。最终配置使用 {fit['policy']['budget']} 个物理 token 的上限，权重为 {fit['policy']['weight']:.2f}，输入表示为 {fit['key'].split('/')[0]}。开发阶段延迟为估算值，表中封存延迟为同步 GPU 的完整检索实测。",
       f"隔离检查中，同一行里一条记录的内容被替换成相同长度的另一段 token，其他记录的输出逐位一致。四条探针与原生前向的最大概率绝对差为 {kernel['max_abs_prob_error']:.6g}。评测还用模型前向钩子独立计数，所有记录分支均通过实际 token 上限。",
       f"四份 LoCoMo 旧证据实际排名为 {', '.join(str(x['rc6']) for x in named)}，均与 RC5 一致。上一轮 64 份 LongMemEval 中，{lock['identical_old_lme']}/64 的前十及顺序与 RC5 完全相同，Recall@10 为 {lock['old_lme']['rc6'][1]:.4f}，固定 16 条为 {lock['old_lme']['fixed'][1]:.4f}。",'','## 新封存集','',
       '| 场景 | 方案 | 题数 | nDCG@10 | 证据 Recall@10 | 中位 ms | P95 ms | 平均神经前向 token |','|---|---|---:|---:|---:|---:|---:|---:|']
    labels={'life_undated':'LifeBench 长历史','life_all':'LifeBench 含日期题','life_dated':'LifeBench 日期或分项','locomo_undated':'LoCoMo','longmem_undated':'LongMemEval-S','timl_undated':'TimlMemBench'}
    arms={'token':'RC6','pool16':'同池固定 16 条','rc5':'RC5'}
    for key,label in labels.items():
        for arm,v in score[key]['arms'].items():
            report.append(f"| {label} | {arms[arm]} | {v['n']} | {v['ndcg']:.4f} | {v['recall']:.4f} | {v['median']:.1f} | {v['p95']:.1f} | {v['tokens']:.0f} |")
    report+=['','| 无日期场景 | nDCG 差及 95% 区间 | 召回差及 95% 区间 | 比固定 16 条多找回 / 漏掉的证据 | 排序胜 / 平 / 负 | 第二次计时 P95 |','|---|---|---|---:|---:|---:|']
    for key in ('life_undated','locomo_undated','longmem_undated','timl_undated'):
        v=score[key];d=v['delta']['pool16'];m=audit['movements'][key]['pool16']
        def fmt(k):
            lo,hi=d[k+'_ci'];return f"{d[k+'_delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        rep=v['arms']['token']
        repeat=f"{rep['repeat_p95']:.1f} ms（{rep['repeat_n']} 题）" if rep['repeat_n'] else '无复测题'
        report.append(f"| {labels[key]} | {fmt('ndcg')} | {fmt('recall')} | {m['gained']} / {m['lost']} | {m['win']} / {m['tie']} / {m['loss']} | {repeat} |")
    report+=['',f"LifeBench 无日期题每题可见 {life['visible'][0]} 至 {life['visible'][1]} 条。共 {audit['same_pool_assertions']} 道无日期题核验了三个方案进入重排的 16 个原文 ID 及顺序完全一致。日期或分项题单列，对照该类题在 RC5 已启用的时间线路线。",
             'Qwen3-Embedding-0.6B 与 Qwen3-Reranker-0.6B 在本机 RTX 5070 Ti Laptop GPU 运行。热索引计时包含查询编码、召回、取段、评分和 GPU 同步。各臂按题随机打散执行顺序，约四分之一的题复测。权重冷启动、文档建库和生成回答另计。',
             '封存前按题目去重，同时排除以往中英文 LifeBench 成对题、以往中文 LoCoMo 题标注过的发言以及以往中文 LongMemEval 题。Timl 额外排除了上轮涉及的整个情境。LifeBench 和 LoCoMo 仍使用同系列的既有人物或对话。',
             f"中文 LongMemEval 有 {split['english_sibling_longmem_id_overlap']}/{lme['arms']['token']['n']} 题在另一项目做过英文同源评测。该面板仅对这条路由作新中文题验证。来源见[固定中文译本](https://huggingface.co/datasets/justis-xu/memory-eval-zh/tree/e209267490c686980b29c1bd9571a01edcde1877)和[Timl 中文固定版本](https://github.com/lyirs/TimlMemBench/tree/447b195344a2feaf995176446379e60632831f94)。",
             '所有新排名在读取评分标注前提交摘要。按人物、对话或历史配对重采样 5,000 次，Timl 另合并同一情境的不同场景。所有无日期面板都要求 nDCG 差的区间下界大于零、召回点估计无损且区间下界至少为 −0.01。LifeBench 无日期和混合 P95 均须小于 250 ms。完整门槛记录于 logs/protocol.json 与 logs/decision.json。','',
             f"OpenCode {reader['model']} 计划 {reader['planned']} 个公开 LoCoMo 提示，获得 {reader['best_valid']} 个格式有效的回答。"]
    for e in reader['errors']:report.append('服务返回 '+str(e.get('message',e.get('http','')))[:180].replace('\n',' '))
    lo,hi=audit['life_p95_ms_ci']['life_undated'];mixlo,mixhi=audit['life_p95_ms_ci']['life_all']
    report+=['',f"按人物重采样，RC6 的 P95 估计在无日期长历史上的 95% 区间为 {lo:.1f}–{hi:.1f} 毫秒，计入日期题后为 {mixlo:.1f}–{mixhi:.1f} 毫秒。门槛判定使用各面板全部首遍计时的 P95 点估计。"]
    novelty=audit['life_evidence_novelty']
    movement=audit['movements']['life_undated']
    ld=score['locomo_undated']['delta']['pool16'];ci=ld['ndcg_ci']
    if not decision['all']:
        report[4:4]=['',f"LifeBench 相较 RC5，RC6 新找回 {movement['rc5']['gained']} 份证据，新增漏证 {movement['rc5']['lost']} 份。相较固定 16 条，新找回 {movement['pool16']['gained']} 份，新增漏证 {movement['pool16']['lost']} 份。nDCG@10 衡量命中证据排得有多靠前。LifeBench 上 RC6 为 {a['ndcg']:.4f}，固定 16 条为 {b['ndcg']:.4f}。LoCoMo 的 nDCG@10 差为 {ld['ndcg_delta']:+.4f}，95% 区间为 [{ci[0]:+.4f}, {ci[1]:+.4f}]。这两处的排序结果使本轮没有达到升级门槛。"]
    report+=['',f"LifeBench 无日期新题中，RC6 有 {novelty['scored_all_16']}/{novelty['new_questions']} 题给全部 16 个候选打了神经分。速度变化也包含了共享前缀、片段长度和批次排布的影响，本次没有单独估计各项贡献。",
             f"另按证据本身检查重叠。LifeBench 无日期新题涉及 {novelty['unique_evidence']} 个不同金标记录，其中 {novelty['previously_annotated_unique_evidence']} 个在此前问题中被标注过。完全没有旧金标记录的题有 {novelty['wholly_novel_questions']} 道。"]
    if novelty['arms']:
        a2=novelty['arms']
        report.append(f"在这个说明性子集上，RC6 的 Recall@10 为 {a2['token']['recall']:.4f}，RC5 为 {a2['rc5']['recall']:.4f}，同池固定 16 条为 {a2['pool16']['recall']:.4f}。版本决定使用完整封存集。")
    report+=['','九个 wheel 已离线安装并逐一验证；真实 MemoryService 入口测试覆盖个人库隔离、来源回执、删除、日期、多跳和四道英文委派回归。诊断原文与实际片段见 logs/diagnosis.json，原索引回放见 logs/life-replay.json，新题逐条排名、金标和计时位于 logs/rankings.gz 与 logs/gold.gz。','']
    report+=['宿主以“原话”事实保存日记时，评分器读取已授权候选的日记正文，回执引用原记忆。离线安装的包经由 MemoryService 走通了这一分支。',
             f'包内使用说明的 policy_path 可指向本机现有的 `{POLICY}`。该策略文件的 SHA-256 为 `{sha(POLICY)}`。本次交付复用已有两个 Qwen3 模型和这个策略文件。','']
    (ROOT/'实验报告.md').write_text('\n'.join(report),encoding='utf8')
    target=TMP.resolve(strict=True);assert target==Path('E:/Moyuan-ZH-Recall-RC6/scratch') and target.parent==ROOT
    tree=[target,*target.rglob('*')];assert not any(p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in tree)
    size=sum(p.stat().st_size for p in tree if p.is_file());shutil.rmtree(target);assert not target.exists()
    save(LOG/'cleanup.json',{'removed_scratch_bytes':size,'scratch_absent':True,'public_corpora_in_ram':True})
    print('release gates',gates,flush=True)
if __name__=='__main__':main()
