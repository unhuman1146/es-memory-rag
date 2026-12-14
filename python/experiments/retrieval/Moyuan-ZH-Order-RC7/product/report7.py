"""Render the paired results and a human-readable review of every prior demotion."""
from env7 import *
import collections,difflib,math
def clean(s):return str(s).replace('\r','').replace('\n',' / ').replace('|','\\|').strip()
def main():
    review=readzip(LOG/'review-with-views.gz');replay=read(LOG/'rank-gap-replay.json')
    current={(z['id'],z['evidence']):z['rc7_rank'] for z in replay}
    audit=read(LOG/'audit.json');res=read(LOG/'results.json');fit=read(LOG/'selected.json');reader=read(LOG/'reader-status.json')
    service=read(LOG/'service.json');pack=read(LOG/'package.json');assert service['offline_installed']
    kit,=(ROOT/'product').glob('*.zip');assert sha(kit)==pack['zip']
    names={'life':'LifeBench','locomo':'LoCoMo','longmem':'LongMemEval-S','timl':'TimlMemBench'}
    caseout=['# RC6 前十内降位的 50 道题','',
       '每题只比较两种方案前十中同时出现的同一份金标记录。数字越小代表名次越靠前。单条换分实验保持其他候选得分和 RC6 权重不动。权重实验保留 RC6 的神经得分。全池换分实验采用固定 16 条的全部文档得分，同时保持 RC6 权重。下文的真实 RC7 名次来自原索引的最终代码回放。','']
    totals={}
    for name in ('locomo','life'):
        panel=[v for v in review if v['source']==name];groups=collections.defaultdict(list)
        for v in panel:groups[v['id']].append(v)
        stats=collections.Counter()
        for v in panel:
            rank=current[v['id'],v['evidence']]
            stats['better']+=rank is not None and rank<v['rc6_rank']
            stats['match']+=rank is not None and rank<=v['fixed_rank']
            stats['worse']+=rank is None or rank>v['rc6_rank']
            stats['lost']+=rank is None
        totals[name]={**stats,'pairs':len(panel),'qs':len(groups)};caseout+=['## '+names[name],'']
        for k,vs in sorted(groups.items()):
            caseout+=['### '+clean(vs[0]['query']),'',f'问题 ID　`{k}`','']
            for v in vs:
                rank=current[k,v['evidence']];new=str(rank) if rank else '前十以外'
                caseout += [f"**证据 {clean(v['evidence'])}**。固定 16 条第 {v['fixed_rank']}，RC6 第 {v['rc6_rank']}，RC7 第 {new}。原候选池位置为 {v['pool']}，RC6 与固定方案的纯神经名次分别为 {v['neural_rank']}、{v['fixed_neural_rank']}。",
                            f"只换该证据的神经分列第 {v['swap_one']}，只换融合权重列第 {v['weight_only']}，全池换回固定方案神经分列第 {v['all_full_same_weight']}。"]
                a=v['rc6_excerpt'];b=v['fixed_view']
                extra=[b[j:l].strip() for op,i,h,j,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op in ('insert','replace')]
                caseout += [f"RC6 实际片段 {v['rc6_excerpt_tokens']} token，固定打分视图 {v['fixed_tokens']} token。"]
                if extra and max(map(len,extra))>=4:
                    snippet=max(extra,key=len);caseout+=['固定视图里多出的一段文字为“'+clean(snippet[:150])+'”。']
                if v['annotated_turns']:
                    caseout += [f"人工标注关联 {len(v['annotated_turns'])} 条发言，其中 {v['retained_full_turns']} 条的整段文字出现在 RC6 片段中。"]
                    for t in v['annotated_turns']:caseout+=['> '+clean(t['speaker_turn'])+'　'+clean(t['text'][:160]),'']
                caseout+=['']
    (ROOT/'逐题复盘.md').write_text('\n'.join(caseout),encoding='utf8')
    life=res['life_undated']['arms'];loc=res['locomo_undated']['arms'];reg=read(LOG/'regression.json');guard=read(LOG/'guards.json')
    report=['# 墨渊 2.4.7 中文证据排序 RC7','',
            '宿主保留 2.4.7，中文稳定扩展保留 0.1.1。'+('所有本轮检索门槛通过，RC7 以可选扩展交付。' if audit['promote'] else '本轮未通过全部升级门槛，RC7 仅供显式启用。'),'',
            f"在 {audit['count']} 道新中文封存题中，{audit['undated_pools']} 道无日期题逐一验证了三种方案进入评分前的 16 个候选 ID 和顺序一致。排名和计时提交 SHA-256 后才读取评测金标。",'',
            '## 旧问题的复盘与修正','',
            '| 数据集 | 问题 | 降位证据 | RC7 超过原 RC6 | RC7 追平或超过固定方案 | 比原 RC6 更靠后（含跌出） | 跌出前十 |','|---|---:|---:|---:|---:|---:|---:|']
    for k,s in totals.items():report+=[f"| {names[k]} | {s['qs']} | {s['pairs']} | {s['better']} | {s['match']} | {s['worse']} | {s['lost']} |"]
    report+=['','LoCoMo 的 27 份对应记录均走点名发言线路。只替换一个神经分，9 份上升。保留融合权重、把整个池的视图换回固定方案，27 份全部上升。在 LifeBench 的 28 份中，单条换分让 8 份上升，单独换融合权重让 17 份上升。不同实验可以改善同一份记录。完整的 50 道题和 55 份证据见《逐题复盘》。','',
        'RC7 先选前十，再在已选记录里排位。对多人对话，选入前十后读取候选的双方对话、用相同 Qwen3 排序器再评分。按神经分差和原入选名次重新排序。日期开头的个人记录在总 token 预算内只做一轮打分，入选边界和最终顺序独立融合。实际记录配置如下。','',
        '`'+json.dumps(fit['policy']['records'],ensure_ascii=False)+'`','',
        f"LifeBench 的 8 份旧证据有 {sum(v['rank']<=10 for v in guard if v['kind']=='life')}/8 仍在前十，LoCoMo 的 4 份有 {sum(v['rank']<=10 for v in guard if v['kind']=='locomo')}/4 仍在前十。前两轮 LongMemEval 的 {reg['identical']}/{reg['count']} 道题前十集合和顺序完全相同。旧题上 RC7 的 Recall@10 为 {reg['means']['rc7'][1]:.4f}，固定 16 条为 {reg['means']['fixed'][1]:.4f}。",'','## 新封存对照','',
        '| 场景 | 策略 | 题数 | nDCG@10 | 证据 Recall@10 | 中位延迟 ms | P95 ms | 平均神经评分条次 | 平均物理 token |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    arms={'token':'RC7','rc6':'RC6','pool16':'固定 16 条'}
    for key in ('life_undated','life_all','locomo_undated','longmem_undated','timl_undated'):
        source,kind=key.split('_');label=names[source]+(' 含日期题' if kind=='all' else '')
        for a in ('token','rc6','pool16'):
            if a not in res[key]['arms']:continue
            v=res[key]['arms'][a];report+=[f"| {label} | {arms[a]} | {v['n']} | {v['ndcg']:.4f} | {v['recall']:.4f} | {v['median']:.1f} | {v['p95']:.1f} | {v['pairs']:.1f} | {v['tokens']:.0f} |"]
    report+=['','| 场景 | nDCG 差及 95% 区间 | 召回差及 95% 区间 | RC7 独有 / 固定独有证据 | nDCG 胜 / 平 / 负 |','|---|---|---|---:|---:|']
    for source in ('life','locomo','longmem','timl'):
        v=audit['comparisons'][source+'_undated']['pool16'];d=v['delta']
        report+=[f"| {names[source]} | {d[0]:+.4f} [{v['ndcg_ci'][0]:+.4f}, {v['ndcg_ci'][1]:+.4f}] | {d[1]:+.4f} [{v['recall_ci'][0]:+.4f}, {v['recall_ci'][1]:+.4f}] | {v['gained']} / {v['lost']} | {' / '.join(map(str,v['win_tie_loss']))} |"]
    report+=['','nDCG@10 同时反映证据有没有进入前十，以及命中的证据是否排得靠前。下表直接在这一轮的新题上与上一版本配对比较。','',
             '| 场景 | RC7 相对 RC6 的 nDCG 差及 95% 区间 | 召回差 | RC7 多命中 / 新漏证据 |','|---|---:|---:|---:|']
    for source in ('locomo','life'):
        v=audit['comparisons'][source+'_undated']['rc6']
        report+=[f"| {names[source]} | {v['delta'][0]:+.4f} [{v['ndcg_ci'][0]:+.4f}, {v['ndcg_ci'][1]:+.4f}] | {v['delta'][1]:+.4f} | {v['gained']} / {v['lost']} |"]
    report+=['','## 延迟与验证边界','',
        '本机 RTX 5070 Ti Laptop GPU、本地 Qwen3-Embedding-0.6B 和 Qwen3-Reranker-0.6B。热索引计时包含查询编码、同池召回、取段、神经评分和设备同步。模型启动、建库和生成另计。LifeBench 全部问题都在同一人物的索引上跑三遍，每遍分别打乱问题和策略顺序。','']
    for k,t in audit['tail'].items():
        label='无日期' if k.endswith('undated') else '含日期'
        report+=[f"- LifeBench {label} P95 为 {t['ms']:.1f}、{t['repeat_ms']:.1f}、{t['third_ms']:.1f} 毫秒。首遍按人物重采样的 95% 区间为 {t['ci'][0]:.1f}–{t['ci'][1]:.1f} 毫秒。"]
    report+=['',f"LifeBench 全部标注记录都未在旧题出现的新题共 {audit['novel_life_n']} 道。"]
    if audit['novel_life']:
        q=audit['novel_life'];report+=[f"这些题上 RC7 / RC6 / 固定 16 条的 nDCG@10 为 {q['token'][0]:.4f} / {q['rc6'][0]:.4f} / {q['pool16'][0]:.4f}，Recall@10 为 {q['token'][1]:.4f} / {q['rc6'][1]:.4f} / {q['pool16'][1]:.4f}。"]
    report+=['','LifeBench 排除了旧题及其对应的中英文成对题，LoCoMo 还排除了此前中文测试标注过的发言。两者沿用公开人物或对话。Timl 排除了前两轮用过的完整情境。56 道 LongMemEval 中文新题的英文同源题已在另一项目测过。各面板按人物、对话或历史配对重采样 5,000 次，Timl 加做按完整情境重采样。','',
            f"OpenCode {reader['model']} 计划 {reader['planned']} 个公开提示，获得 {reader['best_valid']} 个格式有效的回答。"]
    for e in reader['errors']:report+=['服务回执　'+clean(e.get('message',str(e.get('http','')))[:165])]
    report+=['',f'LifeBench 原始索引输入复用本机已有的 `{SEAL}`，本轮新题列表与逐人物文档摘要见 logs/split.json。LoCoMo 和 LongMemEval-S 来自[固定中文译本](https://huggingface.co/datasets/justis-xu/memory-eval-zh/tree/e209267490c686980b29c1bd9571a01edcde1877)，Timl 来自[固定中文版本](https://github.com/lyirs/TimlMemBench/tree/447b195344a2feaf995176446379e60632831f94)。']
    report+=['','门槛要求四个无日期面板相对固定 16 条的 nDCG 差区间下界均大于零，召回点估计无损且区间下界至少为 −0.01。两组 LifeBench 三遍 P95 和首遍区间上界均须低于 250 毫秒。未通过项如下。','']
    report.extend('- `'+k+'`' for k,v in audit['gates'].items() if not v)
    report+=['','新扩展和九个基础 wheel 均经离线安装。真实 MemoryService 入口已覆盖个人库隔离、回执、删除、日期、多跳、对话记录和四道英文委派回归。安装包复用本地模型与专家策略。','']
    report[4:4]=['',
        f"LoCoMo 与 LifeBench 无日期题的 nDCG@10 均高于 RC6。相较同池固定 16 条，两组排序差的 95% 区间均跨过零，两组证据召回率也均低于固定方案。LoCoMo 的上下文复排把 P95 从 RC6 的 {loc['rc6']['p95']:.1f} 毫秒提高到 {loc['token']['p95']:.1f} 毫秒。之前 120 道 LongMemEval 的收益保住了，这批新题上 RC7 与 RC6 的前十逐题相同，召回率低于固定方案。"]
    report+=['生成输入导出在检索评分完成后补上了一个 Python 导入。独立复核逐字节对照封存脚本，确认修改只发生在生成输入导出函数，原始排名的 SHA-256 仍与提交时一致。','']
    (ROOT/'实验报告.md').write_text('\n'.join(report),encoding='utf8')
    save(LOG/'decision.json',{'host':'2.4.7','stable_chinese':'0.1.1','candidate':'0.1.0rc7','all_gates':audit['promote'],'historical_cases':totals,'package_sha256':sha(kit)})
if __name__=='__main__':main()

