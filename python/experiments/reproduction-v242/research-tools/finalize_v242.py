"""Package truthful aggregate evidence; never bundle raw memories, queries or gold."""
from pathlib import Path
import hashlib,json,shutil,importlib.metadata
root=Path('D:/moyuan-next-20261116');source=root/'moyuan-2.4.2';run=root/'runs/v242';out=run/'evaluation';dest=source/'benchmarks/experts'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    cfg=read(out/'frozen-policy.json');q=read(out/'quality-summary.json');lat=read(out/'test-latency.json');tests=read(source/'test-results.json')
    assert tests['version']=='2.4.2' and tests['exit_code']==0 and tests['inputs_stable']
    for rel,digest in cfg['source_files'].items():assert sha(source/rel)==digest,rel
    assert lat['policy_sha256']==sha(out/'frozen-policy.json')
    for name in ('wheel-smoke.json','real-wheel-smoke.json','structured-wheel-smoke.json'):
        assert read(run/name)['version']=='2.4.2'
        dest.mkdir(parents=True,exist_ok=True);shutil.copy2(run/name,dest/name)
    copies=['frozen-policy.json','base-dev-report.json','expert-dev-report.json','calibration-split.json',
        'router-training-provenance.json','probe-calibration-report.json','nested-development-report.json',
        'prediction-checkpoint-audit.json','pre-opening-validation.json','predictions-complete.json','test-opened.json','independent-verification.json',
        'quality-summary.json','external-dependence-audit.json']
    for name in copies:shutil.copy2(out/name,dest/name)
    for split in cfg['splits']:shutil.copy2(out/(split+'-report.json'),dest/(split+'-report.json'))
    for folder,name in [('sealed','protocol.json'),('sealed_external','retired-external-protocol.json')]:shutil.copy2(run/folder/'seal.json',dest/name)
    shutil.copy2(root/'data/perltqa/LICENSE.txt',dest/'PerLTQA-LICENSE.txt')
    for name in ('dev-latency.json','test-latency.json'):
        raw=read(out/name);clean={k:v for k,v in raw.items() if k not in ('records','online_vs_batch_mismatches')}
        clean['online_vs_batch_mismatch_count']=len(raw.get('online_vs_batch_mismatches',[]));clean['raw_sha256']=sha(out/name)
        clean['measurements']=[{k:v for k,v in r.items() if k not in ('id','query_id','result_ids')} for r in raw['records']]
        write(dest/name,clean)
    assets={}
    for name,manifest in cfg['models'].items():
        for filename,entry in manifest['files'].items():assert sha(root/'models'/name/filename)==entry['sha256']
        assets[name]={'revision':manifest['revision'],'files_checked':len(manifest['files']),'all_sha256_match':True,'manifest':manifest}
    write(dest/'asset-verification.json',assets)
    parent=read(out/'parent-policy.json')['experts'];current=cfg['experts']
    preserved={k:parent[k]==current[k] for k in ('legacy','student','scorer','pre_router','post_router','regime_routers')}
    assert all(preserved.values());write(dest/'preserved-comparators.json',{'parent_policy_sha256':sha(out/'parent-policy.json'),'identical':preserved})
    history=[]
    for folder in sorted((out/'trials').glob('*')):
        r=read(folder/'expert-dev-report.json');history.append({'iteration':folder.name,'policy_sha256':sha(folder/'expert-candidate-policy.json'),'selected':r['selected']})
        archive=dest/'development-trials'/folder.name;archive.mkdir(parents=True,exist_ok=True)
        for name in ('expert-candidate-policy.json','expert-dev-report.json','nested-development-report.json'):
            if (folder/name).exists():shutil.copy2(folder/name,archive/name)
    history.append({'iteration':'03-latency-headroom-final','policy_sha256':sha(out/'frozen-policy.json'),'selected':read(out/'expert-dev-report.json')['selected']})
    write(dest/'development-trials.json',{'role':'development, never blind test','trials':history})
    write(dest/'environment.json',{'versions':{p:importlib.metadata.version(p) for p in ('torch','transformers','numpy','jieba','lightgbm','safetensors')},
        'hardware':lat['hardware'],'query_batch_size':1,'neural_batch_size':32,'max_length':512,'version_lock':'2.4.x'})
    raw=[out/(s+'-predictions.json') for s in cfg['splits']]+[out/'test-latency.json',out/'router-training-scored.json',out/'probe-oof-rankings.json',
        run/'predict.log',run/'fit-router-probe.log',run/'fit-probe.log',run/'tests-final-frozen.log']
    write(dest/'raw-evidence-manifest.json',{p.relative_to(root).as_posix():sha(p) for p in raw})
    reproduction=source/'reproduction';reproduction.mkdir(exist_ok=True)
    for name in ('setup_v242.py','prepare_router_v242.py','check_router_generalization.py','validate_v242_predictions.py','audit_external_dependence_v242.py'):
        shutil.copy2(root/'tools'/name,reproduction/name)
    write(reproduction/'manifest.json',{p.name:sha(p) for p in reproduction.glob('*.py')})
    (reproduction/'README.md').write_text('这些是本机开发与审计辅助脚本，包含 D:/moyuan-next-20261116 路径。复现前按实际根目录调整。它们不是安装步骤；setup_v242 会创建独立源码目录，拒绝覆盖。训练辅助脚本只读取明确退役的旧测试；最终新测试需按 tools/evaluate_experts.py 的 freeze/predict/score 顺序执行。nested-development-report 仅对应第一轮无新神经校准的候选，不是最终策略的交叉验证；复现该报告前应将 check_router_generalization.py 的策略输入指向 benchmarks/experts/development-trials/01-routing-only 中的策略，不要使用最终策略冒充同一次实验。\n',encoding='utf-8')
    # Historical evidence is retained byte-for-byte under a clearly named folder.
    historical=root/'moyuan-2.4.1/benchmarks/experts';preserved_files={}
    for p in historical.rglob('*'):
        if p.is_file():
            target=source/'benchmarks/experts-v241'/p.relative_to(historical);assert target.read_bytes()==p.read_bytes()
            preserved_files[p.relative_to(historical).as_posix()]=sha(target)
    write(dest/'historical-evidence-preserved.json',{'source_version':'2.4.1','destination':'benchmarks/experts-v241','files':preserved_files})
    regression={}
    for split,baseline,margin in [('regression_zh','legacy',.005),('old_en','fixed32',.01)]:
        d=q[split]['comparisons'][baseline];regression[split]=d['ndcg10_delta']>=-margin and d['recall10_delta']>=-.01
    primary=all(q[s]['quality_gate_passed'] for s in ('test_zh','test_en'))
    joint=primary and lat['latency_gate_passed'] and all(regression.values())
    summary={'version':'2.4.2','new_blind_queries':1536,'primary_quality_passed':primary,'latency_passed':lat['latency_gate_passed'],
        'regression_checks':regression,'combined_gate_passed':joint,'tests_run':tests['run'],'tests_passed':tests['passed'],
        'tests_skipped':len(tests['skipped']),'online_replay_mismatches':len(lat['online_vs_batch_mismatches']),
        'frozen_policy_sha256':sha(out/'frozen-policy.json'),'version_lock':'2.4.x','no_automatic_2_5_upgrade':True}
    write(dest/'delivery-summary.json',summary)
    (dest/'POLICY_NOTICE.md').write_text('数值策略使用含 GroupAssistBench、PerLTQA 等 CC BY-NC 4.0 开发材料，按非商业评测附件提供，不随 wheel 安装；代码和数据许可分开保留。PerLTQA 是虚构人物记忆，不能称为自然真人聊天。LongMemEval 本轮已退役为回归。源码不包含原始聊天、问题、答案或金标；完整运行材料保留在 D 盘并有哈希清单。开发结果有选择偏差，最终封存结果才用于判断本次人物泛化。\n',encoding='utf-8')
    lines=['# 墨渊 2.4.2：英文修复与动态路由验证','',
        f"**双语封存质量门槛：{'通过' if primary else '未通过'}；低延迟门槛：{'通过' if lat['latency_gate_passed'] else '未通过'}；质量、延迟和旧中英文回归联合门槛：{'通过' if joint else '未通过'}。**",'',
        '版本继续停留在 2.4.2。本次结果不自动构成升级 2.5.0 的依据。这里测的是检索证据排序 nDCG@10 和 Recall@10，不是最终回答准确率。','',
        '## 本轮改变与封存边界','',
        '2.4.1 的新测试没有达到动态收益门槛，结果完整保留在 docs/EXPERT_RESULTS_2.4.1.md 和 benchmarks/experts-v241。其 8 个人物明确退役为路由训练数据；本轮新测试使用之前未打开的另外 8 个人物，中英文各 768 题，两种语言始终按人物成组隔离。中英文存在翻译对应，不能把 1,536 次查询当作 1,536 个独立用户。测试答案在五组预测全部完成并通过哈希／权限检查后才打开。','',
        '最终策略加入查询意图、候选排序分歧和探测证据特征，并重新训练仅在结构化记忆神经路线使用的校准器。旧固定 student、legacy、calibrated 以及顺序对话策略参数不变。中文仍最多探测 8 条；英文可扩展至 16/24/32 条，扩展不重复打分。','',
        '第一轮只有路由特征的开发交叉验证收益约 1 个百分点，未足够稳定，因此继续训练神经校准。nested-development-report.json 属于该旧候选；不能把它当作最终策略的独立验证。最终训练和筛选只使用已公开的开发材料，新测试不参与选择。','',
        'PerLTQA 是作者构造的虚构人物记忆及官方英文翻译，不是真人对话。旧 GroupAssistBench 中文 228 题、REALTALK 英文 624 题和 LongMemEval-S 48 题本轮均为回归。没有读取用户的私有聊天。','',
        '## 检索结果','',
        '| 数据 | 固定新排序器 | 固定校准排序器 | 固定 Qwen3 重排32条 | 动态路由 | 动态 Recall@10 |','|---|---:|---:|---:|---:|---:|']
    titles={'test_zh':'新中文人物 768题','test_en':'新英文人物 768题','regression_zh':'旧中文回归228题','old_en':'旧英文回归624题','external_en':'旧英文长对话回归48题'}
    for split in ('test_zh','test_en','regression_zh','old_en','external_en'):
        m=q[split]['metrics'];lines.append('| '+titles[split]+' | '+' | '.join(f"{m[name]['ndcg10']:.4f}" for name in ('student','calibrated','fixed32','routed'))+f" | {m['routed']['recall10']:.4f} |")
    lines.extend(['','召回率另列，避免只看排序分数掩盖证据覆盖变化：','','| 数据 | 固定新排序器 Recall@10 | 固定Qwen3 Recall@10 | 动态 Recall@10 |','|---|---:|---:|---:|'])
    for split in ('test_zh','test_en','regression_zh','old_en','external_en'):
        m=q[split]['metrics'];lines.append('| '+titles[split]+' | '+' | '.join(f"{m[name]['recall10']:.4f}" for name in ('student','fixed32','routed'))+' |')
    for split in ('test_zh','test_en'):
        r=q[split];best=r['fixed_comparator'];d=r['comparisons'][best];ci=d['cluster_bootstrap_ci95']
        strong=max((m for m in r['metrics'] if m!='routed'),key=lambda m:r['metrics'][m]['ndcg10']);s=r['comparisons'][strong]
        lines.extend(['',f"**{titles[split]}**：相对最强固定低成本排序 {best}，nDCG 差值 {d['ndcg10_delta']:+.4f}；按 8 个人物重采样的 95% 区间 [{ci[0]:+.4f}, {ci[1]:+.4f}]。质量检查：`{json.dumps(r['checks'],ensure_ascii=False)}`。",'',
            f"把所有固定神经预算也算入，最强固定路线是 {strong}，动态与它的 nDCG 差值为 {s['ndcg10_delta']:+.4f}，区间 [{s['cluster_bootstrap_ci95'][0]:+.4f}, {s['cluster_bootstrap_ci95'][1]:+.4f}]。不能把胜过固定低成本排序说成胜过所有固定神经路线。"])
    lines.extend(['','旧英文回归用于检查已知退步是否恢复，其中部分说话者材料已用于训练／校准，因此该项不再是盲测。旧中文保持以原 2.4.0 固定 legacy 排序为参照；完整各路线、召回与差值都在 quality-summary.json。','',
        '## 实际请求延迟与执行一致性','',
        f"硬件：{lat['hardware']}。每语言 {lat['queries_per_language']} 个新测试问题、每题 {lat['repeats']} 轮，各方法顺序均衡打乱。模型与索引已预热，查询向量每次重新计算。",'',
        '| 语言 | 固定新排序器中位 | 固定Qwen3中位/P95 | 动态中位/P95 |','|---|---:|---:|---:|'])
    for lang in ('zh','en'):
        m=lat['metrics'][lang];lines.append(f"| {lang} | {m['student']['median_ms']:.1f} ms | {m['fixed32']['median_ms']:.1f}/{m['fixed32']['p95_ms']:.1f} ms | {m['routed']['median_ms']:.1f}/{m['routed']['p95_ms']:.1f} ms |")
    lines.extend(['',f"最终全量预测采用单条查询编码和生产 rank 方法的实际神经批次，不使用开发阶段的联合批次分数代替在线执行。另一次真实在线计时的前十名与封存预测不一致 **{len(lat['online_vs_batch_mismatches'])} 次**；计时子集的实际质量另存 test-latency.json。",'',
        '计时不包含模型加载、文档向量建索引、长文本窗口预分词、宿主数据库快照和 LLM 回答生成。它是热模型检索延迟，不能宣传成完整助手端到端延迟。','',
        '## 验收条件与覆盖范围','',
        '- 原门槛保持：每种语言相对所有固定低成本排序 nDCG 提升至少 0.015、人物分组区间下界大于 0，另检查英文固定重排、中文历史效果和 Recall 容差。没有因失败降低标准。',
        '- 中文热模型中位不超过 80 ms、P95 不超过 250 ms；英文中位不超过固定 Qwen3 的 80%、P95 不超过其 110%。质量下限为点估计工程容差，不冒充严格统计非劣检验。',
        f"- 完整测试 {tests['run']} 项：{tests['passed']} 通过、{len(tests['skipped'])} 跳过。跳过真实 Hermes SDK 和 ColBERT 环境项，不宣称这些集成已经实测。",
        '- 干净虚拟环境安装 wheel 后，验证离线核心、MCP 换行协议、身份隔离和遗忘；随后实际调用两个 Qwen3 模型，验证 MemoryService 缓存清除、模型释放，以及新增结构化探测路径。小型接线样例不作为质量分数。',
        '- MemoryService 的事实投影不具备基准中的全部文档类型元数据；直接索引基准的分数不能直接当作现有事实投影的个人助手效果。新策略需显式启用，默认离线行为保持。',
        '- 本地封存留出并非第三方双盲。仅有 8 个新人物，且无法排除公开基准进入模型预训练。需要更多不同来源的人类数据才能作更广泛的泛化判断。',
        '- 原始语料、问题、答案、模型权重与缓存不进入源码 ZIP；数值策略作为含非商业数据的评测附件，与核心 wheel 分开。历史评测按原始字节保留。','',
        f"冻结策略 SHA256：`{sha(out/'frozen-policy.json')}`。原始运行记录在 `{out}`，文件哈希见 benchmarks/experts/raw-evidence-manifest.json。",'',
        '数据来源：[PerLTQA](https://github.com/Elvin-Yiming-Du/PerLTQA)、[LongMemEval](https://github.com/xiaowu0162/LongMemEval)、[GroupAssistBench](https://huggingface.co/datasets/tencent/GroupAssistBench)、[REALTALK](https://github.com/danny911kr/REALTALK)。固定模型 revision、全部资产哈希及训练环境在附件中。',''])
    (source/'docs/EXPERT_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
