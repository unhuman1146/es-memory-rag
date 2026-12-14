"""Write the evidence-based version decision and reclaim this experiment's scratch."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import stat
import statistics
from holdout import ROOT,LOG,TMP,read,readzip,save,sha

def main():
    split=read(LOG/'split.json');frozen=read(LOG/'frozen.json');score=read(LOG/'results.json')
    audit=read(LOG/'audit.json');host=read(LOG/'service.json');reader=read(LOG/'reader-status.json')
    excerpt=read(LOG/'excerpt-check.json');package=read(LOG/'package.json')
    rows=readzip(LOG/'rankings.gz');assert len(rows)==audit['queries'] and sha(LOG/'rankings.gz')==read(LOG/'committed.json')['sha']
    assert sha(ROOT/'product/excerpt_check.py')==read(LOG/'excerpt-plan.json')['sha']
    kit,=(ROOT/'product').glob('*.zip');assert sha(kit)==package['zip'] and host['offline_installed']
    gates={}
    for src in ('life','locomo'):
        v=score[src+'_undated']
        for ref in ('fixed','pool16'):
            d=v['delta'][ref]
            gates[src+'_'+ref+'_ndcg_superior']=d['ndcg_ci'][0]>0
            gates[src+'_'+ref+'_recall_preserved']=d['recall_delta']>=-1e-12 and d['recall_ci'][0]>=-.01
            if src=='life':gates[src+'_'+ref+'_p95_faster']=d['p95_delta']<0
    mixed=score['life_all']['arms']['token']
    gates['life_mixed_median_80']=mixed['median']<=80
    gates['life_mixed_p95_250']=mixed['p95']<=250
    gates['dated_identical']=all(score[p+'_dated']['same_previous']==score[p+'_dated']['arms']['token']['n'] for p in ('life','locomo'))
    save(LOG/'decision.json',{'host':'2.4.7','stable_zh':'0.1.1','experimental':'0.1.0rc3','gates':gates,'retrieval_release_gates_passed':all(gates.values()),
         'reader_valid':reader['best_valid'],'reader_complete':reader['best_valid']==reader['planned'] and reader['planned']>0})
    p=frozen['policy'];names={'token':'token 预算与相关片段','fixed':'宿主固定 16 条','pool16':'同一召回池固定 16 条','rc2':'上一候选 RC2'}
    titles={'life_undated':'LifeBench 长历史无日期','locomo_undated':'LoCoMo 外部无日期','life_dated':'LifeBench 日期或分项','locomo_dated':'LoCoMo 日期或分项','life_all':'LifeBench 混合','locomo_all':'LoCoMo 混合'}
    lines=['# 墨渊 2.4.7 中文长历史 token 预算实验','',
        f"宿主版本为 2.4.7，中文稳定扩展为 0.1.1。本轮交付可单独启用的 0.1.0rc3。共核验 {audit['queries']} 道封存题，开发人员与测试人物互斥。",'',
        '## 实现和计量','',
        f"沿用 RC2 的同一个向量与关键词混合召回函数、候选交错顺序和原记录 ID。选定策略对高置信查询最多用 {p['easy_tokens']:,} 个 token，对其他查询最多用 {p['hard_tokens']:,} 个。总量包含重复的指令、问题、模板和每批 padding，模型实际前向矩阵另行计数。单条最多保留 {p['width']} 个正文 token。优先给已有候选保留打分机会，预算不足时缩短片段或减少打分条数。",
        '片段在同一获准检索的原记录内按问题 token 的区分度和连续匹配程度选取。远处的第二段能补充相关问题词时按原文顺序拼接。打分阶段复用本地 Qwen3-Reranker-0.6B 的模板、权重和是非概率，召回使用 Qwen3-Embedding-0.6B。未截短的控制输入与宿主原生打分的最大概率差为 '+str(frozen['native_check'])+'。返回结果继续引用原记录。','',
        '## 封存数据','',
        'LifeBench 使用以前评测过的人物，在以前各轮保存的抽样清单之外选择新的中文问题；同步排除对应中英文题对和归一化问法。只评估查询时至少有 1,000 条可见个人记录的样本，严格排除未来记录。它用于检验大库性能。 [LifeBench 2.0](https://huggingface.co/datasets/C1754955896/Lifebenchv2.0)',
        '外部迁移集采用中文版 LoCoMo 的 10 段公开长对话，均未用来选策略。每份记录含同场会话内最多六轮连续发言，按原顺序保留说话人和日期。题目针对已完成的对话。官方逐轮证据映射回所在记录，因此 Recall@10 衡量命中的原记录，不是逐句命中率。两套语料单独计分。 [中文版数据及版本](https://huggingface.co/datasets/justis-xu/memory-eval-zh/tree/e209267490c686980b29c1bd9571a01edcde1877/locomo)',
        '',f"开发集包含 {frozen['development_n']} 道 LifeBench 题。先冻结算法、预算和语料哈希，再完成全部排名并保存提交哈希，最后打开测试标注。两套固定 16 条分别使用原宿主候选与新召回池。计时包含问题编码、在线候选生成、分词取段、模型打分、排序和 GPU 同步，使用热索引，不含建库、数据库授权快照、冷启动和回答生成。各方案按逐题哈希打散执行顺序，约四分之一的题再次测时。",'',
        '## 主结果','','| 场景 | 方案 | 题数 | nDCG@10 | Recall@10 | 中位 ms | P95 ms | 平均填充后 token | 平均打分条数 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    lines[lines.index('## 主结果'):lines.index('## 主结果')]=['实际宿主管理个人库时，可见记录数还受 max_documents 配置限制。大库盲测直接用已授权时间范围内的完整索引；另在真实服务上核验入口和权限。','']
    for key,title in titles.items():
        stats=score[key]
        for arm,s in stats['arms'].items():
            lines.append(f"| {title} | {names[arm]} | {s['n']} | {s['ndcg']:.4f} | {s['recall']:.4f} | {s['median']:.1f} | {s['p95']:.1f} | {s['tokens']:.0f} | {s['pairs']:.2f} |")
    lines+=['','## 按人物或对话配对的 95% 区间','','| 无日期语料 | 对照 | 排序分差及区间 | 召回率差及区间 | P95 差 ms 及区间 |','|---|---|---|---|---|']
    for src in ('life','locomo'):
        v=score[src+'_undated']
        for ref,d in v['delta'].items():
            def fmt(k,digits):
                diff=d[k+'_delta'];a,b=d[k+'_ci']
                return f'{diff:+.{digits}f} [{a:+.{digits}f}, {b:+.{digits}f}]'
            lines.append(f"| {src} | {names[ref]} | {fmt('ndcg',4)} | {fmt('recall',4)} | {fmt('p95',1)} |")
    lines+=['','每个区间对整个人物或对话重采样 5,000 次。P95 分差小于零表示新路由更快。','',
            '## 取段与预算的实测','']
    for src in ('life','locomo'):
        s=score[src+'_undated'];subset=[r['token']['trace'] for r in rows if r['source']==src and r['kind']=='undated']
        m=excerpt[src]
        full=s['arms']['pool16']['tokens'];actual=s['arms']['token']['tokens'];dd=audit['movements'][src+'_undated']['pool16']
        lines.append(f"- {src} 的可见记录数范围为 {s['scope'][0]}–{s['scope'][1]}。共为 {sum(t['excerpted'] for t in subset)} 条候选选取了缩短的正文。相对同池固定 16 条，实际前向 token 变化 {(actual/full-1)*100:+.1f}%，前十新增 {dd['gained']} 条标注证据，同时漏掉对照命中的 {dd['lost']} 条，按问题计数。")
        lines.append(f"- 在预先指定的 {m['n']} 道 {src} 题上，片段选择与截开头使用相同候选、相同 token 数。选段 / 截开头的 nDCG 为 {m['focused_ndcg']:.4f} / {m['head_ndcg']:.4f}，召回率为 {m['focused_recall']:.4f} / {m['head_recall']:.4f}。当次前 16 个候选的平均标注证据覆盖率为 {m['pool_coverage']:.4f}。这项小样本用于定位收益来源。")
        rr=s['repeated']
        if rr:lines.append(f"- {src} 有 {rr['token']['n']} 道无日期题作延迟复测，排序逐题一致。复测 P95 分别为新路由 {rr['token']['p95']:.1f} ms、宿主固定 16 条 {rr['fixed']['p95']:.1f} ms、同池固定 16 条 {rr['pool16']['p95']:.1f} ms。")
    lines+=['','## 宿主与回答','',f"从成品离线安装六个 wheel 后，以真实 MemoryService 核验了个人库路由、用户隔离、删除、日期证据、两跳 KAG 回执；{host['english_equal']} 道英文入口冒烟题与 RC2 的结果完全相同。英文长尾性能本轮没有单独测量。",
        f"指定提供方 {reader['model']} 计划验证 {reader['planned']} 个输入，实际尝试 {reader['attempts']} 次，单次完整运行中最多取得 {reader['best_valid']} 份有效回答。"]
    if reader['errors']:lines.append('调用记录包含 '+json.dumps(reader['errors'],ensure_ascii=False)+'。')
    if (LOG/'reader-retry.log').exists():lines.append('首次本地验证脚本加载了旧版评测入口，在发起模型请求前退出。修正入口后通过 CLI 和提供方接口实测，上述次数只统计实际请求。')
    lines+=['','## 判定','',
        '严格胜出要求两套无日期语料相对两条固定基线的 nDCG 差值 95% 下界都高于零；召回率点估计持平或提高，且差值下界不低于 -0.01。另检查千条以上中文历史的 P95 低于两条基线，以及既有混合负载 80 ms 中位数和 250 ms P95 目标。','',
        '本轮检索门槛全部通过。' if all(gates.values()) else '本轮仍有发布门槛未通过，正式默认继续使用 2.4.7 和中文稳定扩展 0.1.1。',
        '逐项判定保存在 logs/decision.json。逐题排名、候选 token 预算及实际前向 token 数保存在 logs/rankings.gz。logs/excerpt-check.json 保留等 token 取段对照。安装入口和命令在成品压缩包内。','']
    with (ROOT/'实验报告.md').open('x',encoding='utf8') as stream:
        stream.write('\n'.join(lines));stream.flush();os.fsync(stream.fileno())
    expected=Path('E:/Moyuan-ZH-Token-RC3/scratch');assert TMP.resolve()==expected and expected.parent==ROOT.resolve()
    assert not any(p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in [TMP,*TMP.rglob('*')])
    count=sum(f.stat().st_size for f in TMP.rglob('*') if f.is_file())
    shutil.rmtree(TMP);assert not TMP.exists()
    save(LOG/'cleanup.json',{'removed_task_scratch':True,'bytes_removed':count,'global_lower_bound_before':55119483247})
    print('retained experimental 2.4.7; scratch reclaimed',count)
if __name__=='__main__':main()
