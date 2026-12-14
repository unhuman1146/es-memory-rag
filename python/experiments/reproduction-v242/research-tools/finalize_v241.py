"""Assemble aggregate evidence and an outcome-driven report, without raw questions or labels."""
from pathlib import Path
import hashlib,json,shutil,importlib.metadata
root=Path('D:/moyuan-next-20261116');source=root/'moyuan-2.4.1';run=root/'runs/v241';out=run/'evaluation';dest=source/'benchmarks/experts'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    dest.mkdir(parents=True,exist_ok=True)
    config=read(out/'frozen-policy.json');quality=read(out/'quality-summary.json');latency=read(out/'test-latency.json')
    tests=read(source/'test-results.json');smoke=read(run/'real-wheel-smoke.json');independent=read(out/'independent-verification.json')
    assert tests['version']==smoke['version']=='2.4.1' and tests['exit_code']==0
    for rel,digest in config['source_files'].items():assert sha(source/rel)==digest
    for name in ('frozen-policy.json','base-dev-report.json','expert-dev-report.json','calibration-split.json','support-guard.json',
                 'pre-opening-validation.json','predictions-complete.json','test-opened.json','independent-verification.json','quality-summary.json','external-dependence-audit.json'):
        shutil.copy2(out/name,dest/name)
    for split in config['splits']:shutil.copy2(out/(split+'-report.json'),dest/(split+'-report.json'))
    for name in ('wheel-smoke.json','real-wheel-smoke.json'):shutil.copy2(run/name,dest/name)
    for folder,name in [('sealed','protocol.json'),('sealed_external','external-protocol.json')]:shutil.copy2(run/folder/'seal.json',dest/name)
    shutil.copy2(root/'data/perltqa/LICENSE.txt',dest/'PerLTQA-LICENSE.txt')
    assets={}
    for name,manifest in config['models'].items():
        for filename,entry in manifest['files'].items():assert sha(root/'models'/name/filename)==entry['sha256']
        assets[name]={'revision':manifest['revision'],'files_checked':len(manifest['files']),'all_sha256_match':True,'manifest':manifest}
    write(dest/'asset-verification.json',assets)
    for name in ('dev-latency.json','test-latency.json','old-new-chinese-latency.json'):
        raw=read(out/name);clean={k:v for k,v in raw.items() if k not in ('records','online_vs_batch_mismatches')}
        clean['raw_evidence_sha256']=sha(out/name);clean['online_vs_batch_mismatch_count']=len(raw.get('online_vs_batch_mismatches',[]))
        clean['measurements']=[{k:v for k,v in r.items() if k not in ('id','query_id','result_ids')} for r in raw['records']]
        write(dest/name,clean)
    trials=[]
    for folder in sorted((out/'trials').glob('*')):
        report=read(folder/'expert-dev-report.json')
        trials.append({'iteration':folder.name,'policy_sha256':sha(folder/'expert-candidate-policy.json'),'selected':report['selected']})
    trials.append({'iteration':'05-final','policy_sha256':sha(out/'frozen-policy.json'),'selected':read(out/'expert-dev-report.json')['selected']})
    write(dest/'development-trials.json',{'not_held_out':True,'trials':trials})
    write(dest/'environment.json',{'versions':{p:importlib.metadata.version(p) for p in ('torch','transformers','numpy','jieba','lightgbm','safetensors')},
        'hardware':latency['hardware'],'query_cache_used':False,'neural_batch_size':32,'max_length':512,'version_lock':'2.4.x'})
    raw_files=[out/(s+'-predictions.json') for s in config['splits']]+[out/'test-latency.json',out/'old-new-chinese-latency.json',run/'predict.log',run/'fit-v5.log']
    write(dest/'raw-evidence-manifest.json',{p.relative_to(root).as_posix():sha(p) for p in raw_files})
    (dest/'POLICY_NOTICE.md').write_text('''# 策略与评测附件

最终数值树策略使用 GroupAssistBench、PerLTQA 和 REALTALK 的开发数据。前两者标注 CC BY-NC 4.0；本策略作为非商业评测附件提供，不随 wheel 安装，不自动更改默认检索。代码许可与数据许可分开保留。PerLTQA 为虚构人物记忆及翻译问题；LongMemEval 是构造的长对话基准，不能把这两者统称为自然真人对话。

本目录不包含原始聊天、问题、答案或金标。完整预测、原始计时及数据位于 D 盘运行目录，对应 SHA256 保存在 raw-evidence-manifest.json。旧版本全部评测附件保留；开发集反复选择的结果有选择偏差，最终封存集才用于判断泛化。
''',encoding='utf-8')
    primary=all(quality[s]['quality_gate_passed'] for s in ('test_zh','test_en')) and latency['latency_gate_passed']
    regression={}
    for split,baseline,margin in [('regression_zh','legacy',.005),('old_en','fixed32',.01)]:
        delta=quality[split]['comparisons'][baseline]
        regression[split]=delta['ndcg10_delta']>=-margin and delta['recall10_delta']>=-.01
    joint=primary and all(regression.values())
    summary={'version':'2.4.1','primary_quality_and_latency_passed':primary,'regression_checks':regression,
        'combined_primary_and_regression_passed':joint,'external_challenge_is_secondary':True,
        'external_vs_fixed32':quality['external_en']['comparisons']['fixed32'],'new_tests':1584,'tests_run':tests['run'],'tests_passed':tests['passed'],
        'tests_skipped':len(tests['skipped']),'frozen_policy_sha256':sha(out/'frozen-policy.json')}
    write(dest/'delivery-summary.json',summary)
    lines=['# 墨渊 2.4.1：双语路由封存验证','',
        f"**预先设定的双语质量与延迟门槛：{'通过' if primary else '未通过'}。中文与旧英文回归同时满足：{'是' if joint else '否'}。**",
        '版本保持 2.4.1，不进入 2.5.0。统计结果限定于下述语料、证据粒度、模型和硬件；不等于所有个人助手任务的能力，也不是最终回答准确率。','',
        '## 新封存与历史回归','',
        '新主测试：PerLTQA 未参与开发的 8 个人物，每种语言 768 题。同一人物的中英数据始终在同一划分。它是作者构造的虚构人物记忆，不是真人聊天。另封存 48 道 LongMemEval-S 长对话问题，索引共 23,148 个回合，用官方回合证据标签验证独立来源泛化。两个数据源的测试答案均在所有预测完成并核验后才打开。',
        '', '历史 GroupAssistBench 228 道中文题和 REALTALK 624 道英文题属于已打开的回归数据。旧英文的说话者连通分量分别用于基础训练、校准与开发验证；不能把本轮旧英文结果称为新的盲测。没有使用用户私有聊天。','',
        '排序质量指标均为 nDCG@10；召回为 Recall@10。表中“原中文排序器”是 2.4.0 的固定 student，基线固定 Qwen3 重排使用相同模型、候选配置和长文本窗口。','']
    titles={'test_zh':'新中文人物记忆：768 题','test_en':'新英文人物记忆：768 题','external_en':'新英文长对话：48 题','regression_zh':'旧中文回归：228 题','old_en':'旧英文回归：624 题'}
    for split in config['splits']:
        report=quality[split];lines.extend(['### '+titles[split],'','| 方法 | nDCG@10 | Recall@10 |','|---|---:|---:|'])
        for method,label in [('hybrid','普通混合召回'),('legacy','原中文排序器'),('student','固定新双语排序器'),('calibrated','固定校准排序器'),('fixed32','固定 Qwen3 重排 32 条'),('routed','动态路由')]:
            m=report['metrics'][method];lines.append(f"| {label} | {m['ndcg10']:.4f} | {m['recall10']:.4f} |")
        best=report['fixed_comparator'];delta=report['comparisons'][best];ci=delta['cluster_bootstrap_ci95']
        lines.extend(['',f"相对本集最强固定低成本排序（{best}），nDCG 绝对差 **{delta['ndcg10_delta']:+.4f}**，按 {delta['clusters']} 个独立分组重采样的 95% 区间为 **[{ci[0]:+.4f}, {ci[1]:+.4f}]**。平均神经打分 {report['mean_neural_pairs']:.2f} 条。",''])
        if split in ('test_zh','test_en'):
            lines.extend([f"本语言质量门槛：{'通过' if report['quality_gate_passed'] else '未通过'}；逐项结果：`{json.dumps(report['checks'],ensure_ascii=False)}`。",''])
            strongest=max((m for m in report['metrics'] if m!='routed'),key=lambda m:report['metrics'][m]['ndcg10'])
            d=report['comparisons'][strongest];interval=d['cluster_bootstrap_ci95']
            lines.extend([f"如果把始终执行神经重排的路线也纳入比较，最强固定路线为 {strongest}，动态路由与它的差值为 {d['ndcg10_delta']:+.4f}，区间 [{interval[0]:+.4f}, {interval[1]:+.4f}]。主门槛的低成本排序对照不能被表述为已经胜过所有固定神经预算。",''])
        if split=='external_en':
            audit=read(out/'external-dependence-audit.json')
            lines.extend([f"独立来源不代表独立用户：{audit['pairs_sharing_any_session']} 对问题共享至少一个背景会话，按金标证据会话关联后剩 {audit['evidence_session_components']} 个连通分量。证据会话分组的补充差值区间为 {audit['routed_vs_fixed32_evidence_cluster_ci95']}。该分析属于次要敏感性检查，问题级区间不能当作独立用户泛化证明。",''])
    lines.extend(['## 实际请求延迟','',f"硬件：{latency['hardware']}。每语言 {latency['queries_per_language']} 题、每题 {latency['repeats']} 轮，方法顺序打乱且均衡。模型与授权索引预热；每次查询向量重新计算；不含加载模型、建索引、文档窗口分词、宿主数据库取快照和回答生成。",'',
        '| 语言 / 方法 | 中位延迟 | P95 |','|---|---:|---:|'])
    for lang in ('zh','en'):
        for method in ('student','calibrated','fixed32','routed'):
            m=latency['metrics'][lang][method];lines.append(f"| {lang} / {method} | {m['median_ms']:.1f} ms | {m['p95_ms']:.1f} ms |")
    oldnew=read(out/'old-new-chinese-latency.json')
    lines.extend(['',f"额外用与 2.4.0 计时完全相同的 48 道旧中文题进行同机成对比较：旧路由中位 {oldnew['metrics']['2.4.0']['median_ms']:.1f} ms，新路由中位 {oldnew['metrics']['2.4.1']['median_ms']:.1f} ms。这是回归子集，不是新盲测。",'',
        f"单条在线请求与批量预测的前十名不一致 {len(latency['online_vs_batch_mismatches'])} 次；BF16 编码及神经批大小会改变临界排序。实际在线子集质量另存 test-latency.json 的 online_quality_subset，不能用批量指标代替在线结果。",'',
        '## 门槛与实现边界','',
        '- 主门槛预先封存：每种语言相对最强固定低成本排序的 nDCG 提高至少 0.015，且按人物分组的差值区间下界大于 0；质量与 Recall 下限另检验。比较全部固定专家，避免挑弱基线。',
        '- 中文热模型中位不超过 80 ms、P95 不超过 250 ms；英文中位不超过固定重排的 80%、P95 不超过其 110%。质量下限采用点估计容差，不冒充严格统计非劣检验。',
        '- 两阶段路由允许先打分 8 条，再拒绝神经排序或扩展；宽预算可直接执行。扩展不重复打分。中文策略预算上限 8；英文可选择 16/24/32，超出已观察文档长度范围时回到固定基线。',
        '- 5 次开发迭代及其失利记录保留。新封存测试未用于这些选择；同源另 8 个人物 reserve 仍未打开。封存是本地留出评测，不是第三方双盲，预训练污染无法完全排除。',
        '- 直接索引基准使用其合法文档类型和时间元数据；MemoryService 的事实投影目前不提供完整人物资料类型。安装包接线通过，不等于该投影上的个人助手质量已经获得上述分数。',
        f"- 完整回归 {tests['run']} 项、{tests['passed']} 通过、{len(tests['skipped'])} 跳过；缺少真实 Hermes SDK 和 ColBERT 集成环境的项目明确保留为未覆盖。独立安装 wheel 后另真实调用 Qwen 模型，核验身份、遗忘、快照缓存与模型释放。",
        '- 独立标准库脚本复算所有指标、预测权限／截止时间、分组隔离及冻结哈希。源码包与 wheel 另校验每个文件、CRC 和 RECORD 哈希。默认离线与固定重排入口保留，新策略必须显式启用。','',
        f"冻结策略 SHA256：`{sha(out/'frozen-policy.json')}`。详情见 benchmarks/experts；接入见 EXPERT_MEMORY.md。",'',
        '来源：[PerLTQA 作者仓库](https://github.com/Elvin-Yiming-Du/PerLTQA)、[LongMemEval 作者仓库](https://github.com/xiaowu0162/LongMemEval)、[LongMemEval cleaned 数据](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)、[GroupAssistBench](https://huggingface.co/datasets/tencent/GroupAssistBench)、[REALTALK](https://github.com/danny911kr/REALTALK)。模型为本地 Qwen3-Embedding-0.6B 和 Qwen3-Reranker-0.6B；固定 revision 与全部资产哈希见附件。',''])
    (source/'docs/EXPERT_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
