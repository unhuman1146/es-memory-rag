"""Copy auditable aggregate evidence; never package conversations or gold labels."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import shutil

ROOT=Path('D:/moyuan-next-20261116')
SOURCE=ROOT/'moyuan-2.4.0'
RUN=ROOT/'runs/v24'
OUT=RUN/'evaluation'
DEST=SOURCE/'benchmarks/cascade'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    DEST.mkdir(exist_ok=True,parents=True)
    files=['frozen-policy.json','dev-report.json','student-selection.json','dev-latency-check.json','test_cn-report.json',
           'test_external-report.json','test-opened.json','independent-verification.json','online-parity-audit.json']
    for name in files:shutil.copy2(OUT/name,DEST/name)
    for name in ['asset-verification.json','wheel-smoke.json','real-wheel-smoke.json']:
        shutil.copy2(RUN/name,DEST/name)
    shutil.copy2(RUN/'sealed/seal.json',DEST/'protocol.json')
    shutil.copy2(ROOT/'data/realtalk/LICENSE',DEST/'REALTALK-LICENSE.txt')
    timing=read(OUT/'latency-report.json')
    sanitized={k:v for k,v in timing.items() if k not in ['records','online_vs_batched_top10_mismatches']}
    sanitized['online_vs_batched_top10_mismatch_count']=len(timing['online_vs_batched_top10_mismatches'])
    sanitized['raw_evidence_sha256']=sha(OUT/'latency-report.json')
    sanitized['measurements']=[{k:v for k,v in row.items() if k not in ['query_id','result_ids']} for row in timing['records']]
    write(DEST/'latency-report.json',sanitized)
    versions={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','jieba','lightgbm','narwhals']}
    write(DEST/'environment.json',{'versions':versions,'training_groups':28,'dev_groups':10,
        'training_seed':20261116,'model_assets':read(RUN/'asset-verification.json')})
    (DEST/'POLICY_NOTICE.md').write_text('''# 策略与证据附件

frozen-policy.json 使用腾讯 GroupAssistBench（CC BY-NC 4.0）训练，仅作为非商业评测附件。代码的许可不能授予训练数据或衍生策略的商业使用权；商业使用请换用有授权的数据重新训练。此策略不进入 wheel。

本目录保存本轮的协议、固定策略、模型资产哈希、聚合指标、计时和独立核验；不含原始聊天、问题、答案或金标。完整预测与数据保存在 D 盘运行目录。历史 2.3 证据在上级 benchmarks 中保留。
''',encoding='utf-8')
    cn=read(OUT/'test_cn-report.json');ex=read(OUT/'test_external-report.json')
    tests=read(SOURCE/'test-results.json');smoke=read(RUN/'real-wheel-smoke.json')
    def table(report):
        rows=['| 方法 | nDCG@10 | Recall@10 |','|---|---:|---:|']
        for key,label in [('hybrid','普通混合召回'),('fixed32','同模型固定重排 32 条'),
                          (report['best_fixed_cascade_selected_on_dev'],'开发集最优固定级联'),('routed','新预算路由')]:
            m=report['metrics'][key];rows.append(f'| {label} | {m["ndcg10"]:.4f} | {m["recall10"]:.4f} |')
        return '\n'.join(rows)
    improvement=(cn['metrics']['routed']['ndcg10']/cn['metrics']['fixed32']['ndcg10']-1)*100
    compare=cn['routed_vs_fixed32'];ablation=cn['routed_vs_best_fixed_cascade']
    gate='通过' if timing['joint_primary_gate_passed'] else '未通过'
    methods=timing['methods'];latency=['| 方法 | 中位延迟 | P95 | 平均重排条数 |','|---|---:|---:|---:|']
    for key,label in [('hybrid','混合召回'),('fixed32','固定重排 32'),('best_fixed_cascade','最优固定级联'),('routed','预算路由')]:
        m=methods[key];latency.append(f'| {label} | {m["median_seconds"]*1000:.0f} ms | {m["p95_seconds"]*1000:.0f} ms | {m["mean_pairs"]:.2f} |')
    text=f'''# 墨渊 2.4.0：新封存验证

中文联合质量和延迟门槛：**{gate}**。中文新问题中，新预算路由相对同模型固定 32 条重排的 nDCG@10 变化为 **{improvement:+.1f}%**；查询中位延迟变化为 **{(timing['median_ratio']-1)*100:+.1f}%**。结果只适用于本次固定协议和硬件。

**升级边界：主要收益来自候选排序。动态预算未胜过开发集预选的固定候选排序方案；独立英文集明显退步。新策略仅作为中文评测选项，未替换默认固定重排，也没有在看到测试结果后加入语言回退规则。**

## 中文：228 道未使用的 L2 问题

{table(cn)}

新路由相对固定重排的 nDCG 绝对差为 {compare['delta']:+.4f}，按 12 个聊天群 bootstrap 的 95% 区间为 [{compare['ci95'][0]:+.4f}, {compare['ci95'][1]:+.4f}]。

相对开发集预选的最优固定级联（{cn['best_fixed_cascade_selected_on_dev']}），绝对差为 {ablation['delta']:+.4f}，区间为 [{ablation['ci95'][0]:+.4f}, {ablation['ci95'][1]:+.4f}]。{'该区间支持动态选择优于这个固定级联。' if ablation['ci95'][0]>0 else '该区间不能证明动态选择本身优于最优固定级联，系统提升不能全部归因于路由。'}

测试集预算分布：{json.dumps(cn['budgets'],ensure_ascii=False)}；平均实际重排预算 {cn['mean_pairs']:.2f} 条。

这里使用新问题，但对话语料是旧版的 12 个测试群；169 道题与此前 L1 题共享至少一个金标消息。不能声称这是全新中文对话泛化。旧版 349 道 L1 测试题已退役，未用于本轮拟合。

## 独立来源英文真实对话：624 题

{table(ex)}

相对固定重排的 nDCG 差为 {ex['routed_vs_fixed32']['delta']:+.4f}，95% 区间为 [{ex['routed_vs_fixed32']['ci95'][0]:+.4f}, {ex['routed_vs_fixed32']['ci95'][1]:+.4f}]。此集从未用于调参；10 段对话共享参与者，因此按 3 个说话者连通分量计算区间。104 题因没有有效文本证据被预先排除，不包含图像能力验证。不能把中文收益外推到英文或所有领域。

## 同机在线延迟

{chr(10).join(latency)}

硬件为 {timing['hardware']}；48 个封存中文问题，每题两轮，每轮随机方法顺序。所有方法复用同样的优化内核；包含查询编码、BM25、融合、路由和选中的重排，不含模型加载和文档建索引。每次查询不使用向量缓存。在线与批量预测的前十名不一致记录数为 {len(timing['online_vs_batched_top10_mismatches'])}（具体差异保存在本地原始计时证据）。

查询中位延迟比例为 {timing['median_ratio']:.3f}，P95 比例为 {timing['p95_ratio']:.3f}。相同 48 题的实际逐条请求 nDCG@10：固定重排 {timing['online_metrics_same_48_queries']['fixed32']['ndcg10']:.4f}，新路由 {timing['online_metrics_same_48_queries']['routed']['ndcg10']:.4f}；这是计时子集，不替代完整封存集指标。授权索引缓存另经实际安装包验证：{json.dumps(smoke['snapshot_cache'],ensure_ascii=False)}，遗忘后为空。首次请求和冷启动不等于表中的热模型耗时。

## 实现、核验与边界

- 24 项因果数值特征的候选排序，按群组四折交叉拟合训练预算路由；运行时使用数值树，不依赖 LightGBM。
- 修复无条件上下文编码；最多 4 份完整授权索引缓存，版本变化重新建索引，遗忘和关闭清空。
- 完整回归 {tests['run']} 项，{tests['passed']} 通过，{len(tests['skipped'])} 跳过（真实 Hermes SDK 和真实 ColBERT 环境未配置）。
- 独立 wheel 环境验证版本、资源、MCP、身份隔离与遗忘；另在安装后的 wheel 上真实调用 Qwen 模型和新策略。
- 独立实现复算两套全部排名指标、时间截止、权限候选与数据/策略/源码哈希；源码包和 wheel 在发布时逐文件、CRC 和 RECORD 哈希核验。
- 主门槛预先封存，两个测试全部预测完成后才打开答案；未根据测试结果继续调参。指标衡量引用证据检索，不衡量最终回答质量，不是第三方双盲。预训练污染不能完全排除。

新策略需显式配置 examples/moyuan.cascade-evaluation.json，默认行为不会自动换成未经用户选择的评测策略。训练语料及冻结策略的非商业限制见 benchmarks/cascade/POLICY_NOTICE.md。

冻结策略 SHA256：`{sha(OUT/'frozen-policy.json')}`。

来源：[GroupAssistBench](https://huggingface.co/datasets/tencent/GroupAssistBench)、[REALTALK 作者仓库](https://github.com/danny911kr/REALTALK)、[Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)、[Qwen3 Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)。全部 revision 和哈希见附件。
'''
    (SOURCE/'docs/CASCADE_RESULTS.md').write_text(text,encoding='utf-8')
    write(DEST/'raw-evidence-manifest.json',{str(p.relative_to(ROOT)):sha(p) for p in [OUT/(s+'-predictions.json') for s in ['test_cn','test_external']]+[OUT/'latency-report.json',RUN/'fit.log',RUN/'reselect.log',RUN/'test.log',ROOT/'tools/reselect_v24.py']})
    print(json.dumps({'joint_gate':timing['joint_primary_gate_passed'],'cn_relative_gain_percent':improvement,
        'median_latency_change_percent':(timing['median_ratio']-1)*100,'evidence_files':len(list(DEST.iterdir()))}))


if __name__=='__main__':main()
