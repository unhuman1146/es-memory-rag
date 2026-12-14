from env8 import *
def main():
    audit=read(LOG/'audit.json');stats=read(LOG/'results.json');fit=read(LOG/'selected.json');reg=read(LOG/'regression.json')
    cases=read(LOG/'case-views.json');ranks={r['id']:r for r in read(LOG/'guards.json')};reader=read(LOG/'reader.json')
    scope=read(LOG/'split.json');host=read(LOG/'service.json');package=read(LOG/'package.json')
    assert host['offline_installed'] and reader['model']=='opencode/hy4-flash-free'
    title={'life':'LifeBench','locomo':'LoCoMo','longmem':'LongMemEval-S','timl':'TimlMemBench'};arms={'token':'RC8','rc7':'RC7','pool16':'同池固定 16 条'}
    how=['烘焙报名的日程标题落在首尾两个片段的间隙。RC7 保留了排课时间和联系老师的正文，但丢了“联系烘焙课报名”这几个直接对应问题的字。',
         '理财笔记的标题和第一句落在间隙。RC7 能读到定投频率、指数和模拟账户，缺失了作者自述开始学习理财的句子。',
         'RC7 为会话挑中了助手比较聚类算法的段落。完整视图前部有用户自述带领数据分析团队完成市场分析，这是“领导过几个项目”的直接证据。']
    names=['烘焙课报名日程','理财学习笔记','用户带队做市场分析的会话']
    text=['# 墨渊 2.4.7 中文按需补读 RC8','',
         '当前宿主 2.4.7，中文稳定扩展 0.1.1。本轮候选通过全部预注册门槛。' if audit['promote'] else '当前宿主继续锁在 2.4.7，中文稳定扩展为 0.1.1。RC8 仅作为可选实验扩展交付。','',
         '## 三份旧证据','',
         '| 证据 | 池内位置 | RC7 入选名次 | 固定 16 条 | 单换证据得分 | 只换融合权重 | RC8 实测 |','|---|---:|---:|---:|---:|---:|---:|']
    cases=sorted(cases,key=lambda r:(r['kind']=='roles','sunyuwei' in r['id']))
    for name,r in zip(names,cases):
        hit=ranks[r['id']]['rank'] or '前十外';text.append(f"| {name} | {r['pool']} | {r['rc7']} | {r['fixed']} | {r['swap_one']} | {r['weight_only']} | {hit} |")
    for name,r,detail in zip(names,cases,how):
        text+=['',f"**{name}**　{r['query']}",detail+f" RC7 读了 {r['rc7_tokens']} 个 token，固定方案读了 {r['fixed_tokens']} 个。"]
    text+=['','三次单条换分都保持其他候选的分数和 RC7 权重。示例均为开发题。旧输入、完整视图和分数在 logs/case-views.json，最终名次来自原始索引上的完整检索入口。','',
           '## 已冻结的路由','',
           f"个人记录先处理格式，再按 {fit['policy']['records']['budget']} 个物理 token 的上限重排。输入方案为 {fit['policy']['records']['view']}。前十入选权重和内部排序权重分别为 {fit['policy']['records']['select']:.2f} 和 {fit['policy']['records']['order']:.2f}。",
           f"多人对话先看首轮神经得分的差距以及稠密和关键词召回的一致程度。需要上下文时最多重读 {fit['policy']['dialogue']['depth']} 条候选，总补读预算为 {fit['policy']['dialogue']['budget']} 个 token。排序限于已经选中的候选。角色式长会话在满足置信条件时复核第 {fit['policy']['roles']['start']+1} 至 {fit['policy']['roles']['end']} 名，以完整视图比较第十名内外的证据，最多换入一条。",
           f"历史回放覆盖 {reg['longmem_count']} 道 LongMemEval 题。早先 120 道的 Recall@10 为 RC8 {reg['longmem_prior120']['rc8'][1]:.4f}、旧路由 {reg['longmem_prior120']['previous'][1]:.4f}、固定 16 条 {reg['longmem_prior120']['fixed'][1]:.4f}。8 份 LifeBench 和 4 份 LoCoMo 旧回归证据仍有 {reg['guards']}/12 在前十。",'',
           '## 全新封存集','',
           f"共 {audit['n']} 道新题，其中 {audit['same_pool']} 道无日期题验证了三个方案的 16 个原始候选 ID 和顺序全部相同。日期题沿用已有时间线路由。提交完整排名与耗时的摘要后才进行金标评分。",'',
           '| 面板 | 方案 | 题数 | nDCG@10 | 证据 Recall@10 | 热索引 P95 ms | 平均神经评分条次 |','|---|---|---:|---:|---:|---:|---:|']
    for key in ('life_undated','life_all','locomo_undated','longmem_undated','timl_undated'):
        if key not in stats:continue
        for arm in ('token','rc7','pool16'):
            if arm not in stats[key]['arms']:continue
            x=stats[key]['arms'][arm];lab=title[key.split('_')[0]]+(' 含日期题' if key=='life_all' else '')
            text.append(f"| {lab} | {arms[arm]} | {x['n']} | {x['ndcg']:.4f} | {x['recall']:.4f} | {x['p95']:.1f} | {x['pairs']:.1f} |")
    text+=['','| 无日期面板 | 对照 | nDCG 差及 95% 区间 | 召回差及 95% 区间 | 多命中 / 新漏证据 |','|---|---|---:|---:|---:|']
    for key,vs in audit['effects'].items():
        if not key.endswith('_undated'):continue
        for a,v in vs.items():
            n,r=v['delta'];nc=v['ndcg_ci'];rc=v['recall_ci']
            text.append(f"| {title[key.split('_')[0]]} | {arms[a]} | {n:+.4f} [{nc[0]:+.4f}, {nc[1]:+.4f}] | {r:+.4f} [{rc[0]:+.4f}, {rc[1]:+.4f}] | {v['added']} / {v['lost']} |")
    text+=['','## 延迟与适用范围','']
    for key,v in audit['tails'].items():
        text.append(f"- LifeBench {'含日期' if key=='life_all' else '无日期'}三遍 P95 为 {v['ms']:.1f}、{v['repeat_ms']:.1f}、{v['third_ms']:.1f} 毫秒。首遍按人物重采样的 95% 区间为 {v['ci'][0]:.1f}–{v['ci'][1]:.1f} 毫秒。")
    l=stats['locomo_undated'];route=audit['routes']['locomo_undated'];ci=l['delta']['rc7']['p95_ci']
    text+=['',f"LoCoMo 新题中 {route['reread']}/{route['n']} 题触发补读，共补读 {route['extra_pairs']} 条。首遍 P95 相对 RC7 的配对 95% 差值区间为 [{ci[0]:+.1f}, {ci[1]:+.1f}] 毫秒。第二遍全题 P95 为 RC8 {l['arms']['token']['repeat_p95']:.1f}、RC7 {l['arms']['rc7']['repeat_p95']:.1f} 毫秒。",
           '本机 RTX 5070 Ti Laptop GPU，Qwen3-Embedding-0.6B 和 Qwen3-Reranker-0.6B。热索引计时从查询编码算到最后一次 GPU 同步，建库与回答生成另计。不同方案按题和轮次打乱顺序。置信区间用人物、对话或历史配对重采样 5,000 次。','',
           f"LifeBench 排除了历轮同题和中英文成对题，仍有 {audit['wholly_new_life']} 道无日期题所用的全部标注记录也未在过去被标注。LoCoMo 排除了以往已标注发言。中文 LongMemEval 有 {scope['english_sibling_longmem_id_overlap']} 道题在另一英文项目里评过同源题。"]
    if 'timl_undated' not in stats:text.append('Timl 的公开中文集已经没有符合本轮排除规则的全新情境，未计入成绩。')
    previous=reg['locomo']
    text+=['',f"上一轮的 {reg['locomo_count']} 道 LoCoMo 题，原样回放后的 nDCG@10 为 RC6 {previous['rc6'][0]:.4f}、RC7 {previous['rc7'][0]:.4f}、RC8 {previous['rc8'][0]:.4f}。这些题用于开发回归，表中的新题另行统计。",'', '## 发布门槛','']
    labels={'locomo_faster':'LoCoMo 的 P95 下降，配对差的 95% 区间完全低于零','recovered_three':'本轮复盘的三份证据全部回到前十','kept_twelve':'之前修复的十二份证据全部留在前十','past_longmem':'早先 120 题 LongMemEval 保住原有召回收益','new_longmem':'新 LongMemEval 召回同时达到 RC7 和固定 16 条','primary_sample':'三个主要无日期面板各有至少 25 道新题','new_timl_world_available':'Timl 有全新的可评测情境'}
    for ds in ('life','locomo','longmem','timl'):
        pref=ds+'_undated';label=title[ds]
        labels.update({pref+'_better_rank':label+' 相对固定 16 条的 nDCG 差异区间完全高于零',pref+'_recall':label+' 相对固定 16 条的召回点估计与区间达到门槛',pref+'_preserve_rank':label+' 新题 nDCG 至少达到 RC7'})
    labels.update(life_all_latency='中文长历史混合面板三遍 P95 和首遍区间上界均低于 250 毫秒',life_undated_latency='中文长历史无日期面板三遍 P95 和首遍区间上界均低于 250 毫秒')
    for key,ok in audit['gates'].items():text.append(f"- {'通过' if ok else '未达标'}　{labels[key]}")
    text+=['','## HY4 串行双路','',
           f"每题分别给 {reader['model']} 两份上下文，一份来自 RC8，一份来自固定 16 条。使用实际 OpenCode CLI，显式设置会话标题。两路先后次序按题打散，同时只允许一个请求。计划 {reader['planned_pairs']} 对，实际调用 {reader['attempts']} 次，得到 {reader['valid']} 个有效回答、{reader['complete_pairs']} 对完整对照。"]
    if reader['complete_pairs']:
        for a,v in reader['metrics'].items():text.append(f"- {arms[a]} 的规范化精确答案率为 {v['exact']:.3f}，引用证据召回率为 {v['citation_recall']:.3f}。")
    if reader['stop']:text.append('本次停止状态为 '+reader['stop']+'。逐次起止时间和状态在 logs/reader.json。')
    text+=['','免费模型接入方式见 [OpenCode 官方说明](https://opencode.ai/docs/console/api/inference/)。公开语料使用[固定中文译本](https://huggingface.co/datasets/justis-xu/memory-eval-zh/tree/e209267490c686980b29c1bd9571a01edcde1877)。','',
           '## 交付','', '宿主 2.4.7 与十个扩展 wheel 已离线安装，并经真实 MemoryService 验证个人库隔离、来源、删除、日期、多跳、日记、多人对话和英文委派。已有 Qwen3 模型和专家策略原地复用。','']
    (ROOT/'实验报告.md').write_text('\n'.join(text),encoding='utf8')
    save(LOG/'decision.json',{'host':'2.4.7','stable_chinese':'0.1.1','candidate':'0.1.0rc8','promote':audit['promote'],'gates':audit['gates'],'kit':package['zip']})
if __name__=='__main__':main()

