"""Summarize preregistered results and remove only this experiment's verified scratch tree."""
import shutil,stat,statistics
from env5 import *
def main():
    s=read(LOG/'results.json');aud=read(LOG/'audit.json');pol=read(LOG/'locked.json');spl=read(LOG/'split.json')
    replay=read(LOG/'final-replay.json');rd=read(LOG/'reader-status.json');service=read(LOG/'service.json');pkg=read(LOG/'package.json');rows=readzip(LOG/'rankings.gz')
    assert service['offline_installed'] and len(rows)==aud['n']==sum(spl['counts'].values())
    gates={'old_four':all(r['rc5']<=10 for r in replay),'old_longmem':pol['old_lme']['rc5'][1]>=pol['old_lme']['rc4'][1] and pol['old_lme']['rc5'][1]>pol['old_lme']['fixed'][1]}
    for src in ('life','locomo','longmem','timl'):
        d=s[src+'_undated']['delta']['pool16']
        gates[src+'_ndcg']=d['ndcg_ci'][0]>0
        gates[src+'_recall']=d['recall_delta']>=-1e-12 and d['recall_ci'][0]>=-.01
    current=s['longmem_undated']
    world=aud['timl_world_cluster']
    gates['timl_world_cluster']=world['ndcg_ci'][0]>0 and world['recall_delta']>=-1e-12 and world['recall_ci'][0]>=-.01
    gates['new_longmem_gain']=current['delta']['pool16']['recall_delta']>0 and current['delta']['rc4']['recall_delta']>=-1e-12
    gates['life_long_p95']=s['life_undated']['arms']['token']['p95']<250
    gates['life_mixed_p95']=s['life_all']['arms']['token']['p95']<250
    gates['date_identical']=s['life_dated']['identical_previous']==s['life_dated']['arms']['token']['n']
    save(LOG/'decision.json',{'host':'2.4.7','stable_chinese':'0.1.1','extension':'0.1.0rc5','all':all(gates.values()),'gates':gates})
    labels={'locomo_undated':'LoCoMo 无日期','life_undated':'LifeBench 长历史','life_all':'LifeBench 含日期题','life_dated':'LifeBench 日期或分项','longmem_undated':'LongMemEval-S','timl_undated':'TimlMemBench 中文原始发言'}
    names={'token':'RC5','pool16':'同池固定 16 条','rc4':'RC4'}
    report=['# 墨渊 2.4.7 中文个人记忆重排 RC5','',
       ('封存集所有预注册检索门槛通过。实验扩展继续独立交付，宿主为 2.4.7。' if all(gates.values()) else '宿主继续锁在 2.4.7，中文稳定扩展保留 0.1.1。RC5 只作为可显式启用的实验扩展交付。'),
       f"本轮在 {len(rows)} 道封存题上提交完整排名后开标，按人物、对话或历史做 5,000 次配对重采样。",'','## 已知问题回放','',
       '| 旧 LoCoMo 问题 | 固定 16 名次 | RC4 名次 | RC5 名次 |','|---|---:|---:|---:|']
    report.extend(f"| {r['query']} | {r['pool16']} | {r['rc4']} | {r['rc5']} |" for r in replay)
    life_result=s['life_undated'];loc_result=s['locomo_undated']
    report[4:4]=['',f"新封存题上，LifeBench 长历史 P95 为 {life_result['arms']['token']['p95']:.1f} ms，但相对同池固定 16 条的召回差为 {100*life_result['delta']['pool16']['recall_delta']:+.2f} 个百分点，95% 区间为 [{100*life_result['delta']['pool16']['recall_ci'][0]:+.2f}, {100*life_result['delta']['pool16']['recall_ci'][1]:+.2f}]。LoCoMo 的召回差为 {100*loc_result['delta']['pool16']['recall_delta']:+.2f} 个百分点。新 LongMemEval 的前十顺序与 RC4 相同的有 {current['identical_previous']}/{current['arms']['token']['n']} 道，召回差为 {100*current['delta']['pool16']['recall_delta']:+.2f} 个百分点，其区间下界为 {100*current['delta']['pool16']['recall_ci'][0]:.2f}。LongMemEval 自身的 P95 为 {current['arms']['token']['p95']:.1f} ms。"]
    report+=['','两个舞蹈工作室问题的证据均在候选池内。多个候选谈论同一主题时，原记录会混入另一位参与者对同一话题的回应。RC5 在提问点名说话人且多数候选呈现多人对话时，单独抽出该说话人的发言，再用中文问题选择相关片段并打神经分。按原始记录 ID 返回证据。实现没有使用特定人名、题目 ID 或标准答案。',
             f"开发时对 {read(LOG/'frozen.json')['named_dev']} 道旧的点名题比较了两种做法。单次按说话人重排的 Recall@10 为 {pol['named_calibration']['single'][1]:.4f}，开发初选的整段二次重排为 {pol['named_calibration']['initial'][1]:.4f}。最终冻结单次打分。四道历史问题属于开发回归。",
             f"上一轮原有的 48 份 LongMemEval 历史全部重放，{pol['identical_old_lme']}/48 的前十名及顺序与 RC4 完全相同。RC5、RC4、同池固定 16 条的 Recall@10 分别为 {pol['old_lme']['rc5'][1]:.4f}、{pol['old_lme']['rc4'][1]:.4f}、{pol['old_lme']['fixed'][1]:.4f}。",'',
             '## 新封存结果','','| 场景 | 方案 | 题数 | nDCG@10 | 证据 Recall@10 | 中位 ms | P95 ms | 平均前向 token |','|---|---|---:|---:|---:|---:|---:|---:|']
    for key in labels:
        for arm,v in s[key]['arms'].items():
            report.append(f"| {labels[key]} | {names[arm]} | {v['n']} | {v['ndcg']:.4f} | {v['recall']:.4f} | {v['median']:.1f} | {v['p95']:.1f} | {v['tokens']:.0f} |")
    report+=['','| 无日期场景 | nDCG 差及 95% 区间 | Recall 差及 95% 区间 | 多找回 / 漏失证据条数 | 排序胜 / 平 / 负 |','|---|---|---|---:|---:|']
    for key in ('locomo_undated','life_undated','longmem_undated','timl_undated'):
        d=s[key]['delta']['pool16'];move=aud['movements'][key]['pool16']
        def interval(k):
            lo,hi=d[k+'_ci'];return f"{d[k+'_delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        report.append(f"| {labels[key]} | {interval('ndcg')} | {interval('recall')} | {move['gained']} / {move['lost']} | {move['win']} / {move['tie']} / {move['loss']} |")
    report+=['','证据增减按问题与证据记录配对计数。Recall 先按每题的全部金标证据求比例，再对问题取平均。各无日期面板预先要求 nDCG 收益区间下界大于零，Recall 点估计无损且区间下界至少为 −0.01。LongMemEval 另要求 RC5 在新题上保持相对固定 16 的正收益，同时相对 RC4 召回无损。','',
             '## 中文长历史延迟和模型开销','',
             f"真实 Qwen3-Embedding-0.6B 与 Qwen3-Reranker-0.6B 均在本机 RTX 5070 Ti Laptop GPU 上运行。无日期 LifeBench 每题可见 {s['life_undated']['visible'][0]} 至 {s['life_undated']['visible'][1]} 条记录。单人记录使用 {pol['policy']['easy']} / {pol['policy']['hard']} token 预算。角色式会话保留 RC4 的相关片段，通过内存复用文档 token、向量化计算滑窗减少重复处理。文档缓存限制为单索引 32 MiB，每条查询独立打分。",
             f"本轮 {aud['same_pool_assertions']} 道无日期题逐题核验三个方案进入神经重排的 16 个原始候选 ID 及顺序完全相同。日期题委派给时间线路线。排序与耗时取同题乱序运行的首轮记录，约四分之一的问题额外复测。所报 P95 包含查询编码、召回、取段、重排和 GPU 同步。建索引、首次载入权重、宿主权限快照及生成回答另计。"]
    idx=readzip(LOG/'index-costs.gz');nz=[x for x in idx if x['cached_docs']]
    for key in ('life_undated','locomo_undated','longmem_undated','timl_undated'):
        method=s[key]['arms']['token']
        if method['repeat_n']:report.append(f"{labels[key]} 有 {method['repeat_n']} 题做了第二次计时，RC5 复测 P95 为 {method['repeat_p95']:.1f} ms。")
    report.append(f"Timl 将相同情境的不同场景合并成 {world['clusters']} 个簇后，nDCG 差的 95% 区间为 [{world['ndcg_ci'][0]:+.4f}, {world['ndcg_ci'][1]:+.4f}]。")
    if nz:report.append(f"对实际建立文档 token 缓存的 {len(nz)} 个索引，缓存额外构建耗时的中位数为 {statistics.median(x['document_token_cache_ms'] for x in nz):.1f} ms，单索引最大缓存为 {max(x['bytes'] for x in nz):,} 字节。用户首次查询若同时触发建库，还需承担该阶段。")
    import numpy as np
    charges={x['group']:x['document_token_cache_ms'] for x in idx}
    first_use=[r['token']['ms']+charges[r['group']] for r in rows if r['source']=='longmem']
    report.append(f"LongMemEval 每份历史只测一个新问题。将该索引专为 RC5 建立文档 token 缓存的时间加回该题后，P95 为 {np.quantile(first_use,.95):.1f} ms；此值仍另计三个方案共用的基础建库时间。")
    report+=['','## 新题的范围与版本决定','',
             '中文 LifeBench 排除已用的中英文问题对。中文 LoCoMo 使用旧对话的新题，并排除了历次中文封存题标注过的发言。LongMemEval 排除前轮中文题和早期检索实验缓存中的同源 ID。',
             f"在另一项全量英文评测中，本次 {spl['english_sibling_longmem_id_overlap']}/64 个 LongMemEval 问题已有英文同源记录。LoCoMo 也来自历史英语评测覆盖的对话。两者是对冻结路由的新中文封存验证。为检验独立语料的泛化，另加入 64 道首次纳入本系列、来自中文原始对话的 TimlMemBench 题。",
             'Timl 仅衡量可回答问题的原始发言检索。每题只检索同一情境、同一对话场景、截至指定会话末尾的文本。LongMemEval 按提问的分钟过滤未来记录，遇到重复会话 ID 的历史预先排除。文档文本不含证据标注。数据来源见 [中文公共译本](https://huggingface.co/datasets/justis-xu/memory-eval-zh/tree/e209267490c686980b29c1bd9571a01edcde1877) 和 [TimlMemBench 固定版本](https://github.com/lyirs/TimlMemBench/tree/447b195344a2feaf995176446379e60632831f94)。',
             '通过的预注册门槛为 '+ '、'.join(k for k,v in gates.items() if v)+'。','未通过的预注册门槛为 '+('、'.join(k for k,v in gates.items() if not v) or '无')+'。',
             f"OpenCode {rd['model']} 抽测计划含 {rd['planned']} 个公开提示，获得 {rd['best_valid']} 个格式有效回答。"]
    for err in rd['errors']:report.append('服务返回 '+str(err.get('message',err.get('http','')))[:160].replace('\n',' '))
    report+=['','八个 wheel 已离线安装并验证文件内容。真实 MemoryService 入口验证了个人库隔离、来源回执、删除、日期检索、多跳检索及四道英文委派回归。完整排名、金标 ID、物理 token、计时、旧题逐候选神经分和独立复算结果均随日志提供。','']
    (ROOT/'实验报告.md').write_text('\n'.join(report),encoding='utf8')
    target=TMP.resolve(strict=True)
    assert target==Path('E:/Moyuan-ZH-Rank-RC5/scratch') and target.parent==ROOT
    tree=[target,*target.rglob('*')];assert not any(p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in tree)
    byte_count=sum(p.stat().st_size for p in tree if p.is_file());shutil.rmtree(target)
    save(LOG/'cleanup.json',{'removed_scratch_bytes':byte_count,'scratch_absent':not target.exists(),'corpora_streamed_into_ram':True})
    print('gates',gates,flush=True)
if __name__=='__main__':main()
