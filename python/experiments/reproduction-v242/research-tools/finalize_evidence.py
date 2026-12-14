from collections import Counter
from pathlib import Path
import hashlib,json,shutil

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT/'moyuan-2.3.0'
RUN=ROOT/'runs/evaluation'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    report=read(RUN/'test-report.json');latency=read(RUN/'latency-report.json')
    freeze=read(RUN/'frozen-policy.json');seal=read(ROOT/'runs/sealed/seal.json')
    assert report['frozen_policy_sha256']==sha(RUN/'frozen-policy.json')
    assert latency['policy_sha256']==sha(RUN/'frozen-policy.json')
    assert not any(sha(PROJECT/f)!=h for f,h in report['source_files'].items())
    target=PROJECT/'benchmarks'
    for original,name in [('test-report.json','real_memory_test.json'),('dev-report.json','real_memory_dev.json'),
                          ('latency-report.json','real_memory_latency.json'),('frozen-policy.json','frozen_memory_policy.json')]:
        shutil.copy2(RUN/original,target/name)
    shutil.copy2(ROOT/'runs/installed-real-memory-smoke.json',target/'real_memory_wheel_smoke.json')
    public_seal={k:seal[k] for k in ['dataset','revision','license','counts','messages','source_files','split_files',
                                    'temporal_rule','primary_metric','promotion_gate','limitations']}
    public_seal.update(original_seal_sha256=sha(ROOT/'runs/sealed/seal.json'),
                       group_counts={k:len(v) for k,v in seal['groups'].items()},
                       exclusions_by_reason=dict(Counter(x['reason'] for x in seal['exclusions'])),
                       raw_corpus_questions_gold_and_group_names_bundled=False)
    write(target/'real_memory_protocol.json',public_seal)
    config=read(PROJECT/'examples/moyuan.learned.json')
    config['rag']['learned']['policy_path']=str(target/'frozen_memory_policy.json').replace('\\','/')
    write(PROJECT/'examples/moyuan.learned-evaluation.json',config)
    metrics=report['metrics'];compare=report['routed_vs_hybrid'];strong=report['routed_vs_same_reranker']
    gain=compare['delta'];relative=gain/metrics['hybrid']['ndcg10']*100
    lines=['# 墨渊 2.3.0：真实中文记忆检索结果','',
        ('封存测试达到预先约定的混合检索改进门槛。' if report['promotion_gate_passed'] else
         '封存测试没有达到全部预先约定的混合检索改进门槛；不能据此宣称稳定优于混合检索。'),'',
        f"349 个留出问题来自 12 个完整聊天群；训练 / 调参 / 测试为 795 / 209 / 349，群间不重叠。语料共 {seal['messages']:,} 条匿名中文群聊消息。",'',
        '| 方法 | nDCG@10 | Recall@10 | MRR@10 | Hit@10 |',
        '|---|---:|---:|---:|---:|']
    names={'hybrid':'同模型 BM25 + 向量混合检索','rerank':'同混合检索 + 同 Qwen3 重排',
           'context':'上下文召回 + 上下文重排','routed':'墨渊训练路由'}
    for method,name in names.items():
        m=metrics[method];lines.append('| '+name+' | '+' | '.join(f'{m[k]:.4f}' for k in ['ndcg10','recall10','mrr10','hit10'])+' |')
    lines += ['',f"路由相对混合检索：nDCG@10 绝对变化 {gain:+.4f}，相对变化 {relative:+.1f}%；按聊天群 bootstrap 的 95% 区间 [{compare['ci95'][0]:+.4f}, {compare['ci95'][1]:+.4f}]。",
        f"路由相对固定同模型重排：绝对变化 {strong['delta']:+.4f}，95% 区间 [{strong['ci95'][0]:+.4f}, {strong['ci95'][1]:+.4f}]。"+
        ('区间跨 0，不能认定路由稳定优于固定重排。' if strong['ci95'][0]<=0<=strong['ci95'][1] else ''),
        f"测试路由分布：`{json.dumps(report['route_counts'],ensure_ascii=False)}`。每次选定路线最多重排 32 个候选；并非同时运行三个重排器。",
        f"诊断用 Recall@64：普通候选池 {report['candidate_recall64']['plain']:.4f}，上下文候选池 {report['candidate_recall64']['context']:.4f}。这不是最终前 10 条的召回率。",'',
        '## 成本与可用性','',
        f"真实模型为 Qwen3-Embedding-0.6B（1024 维）和 Qwen3-Reranker-0.6B；固定 revision 和官方权重 SHA256 均已校验。硬件为 {latency['hardware']}。",'',
        '| 方法 | 查询延迟中位数 | P95 | 平均重排对数 |','|---|---:|---:|---:|']
    for method,name in names.items():
        m=latency['methods'][method]
        lines.append(f"| {name} | {m['median_seconds']:.3f} 秒 | {m['p95_seconds']:.3f} 秒 | {m['mean_reranker_pairs']:.1f} |")
    lines += ['',f"延迟来自 24 个按固定哈希选择的留出问题，允许历史规模 {latency['corpus_documents_range'][0]}–{latency['corpus_documents_range'][1]} 条。包含实际查询编码、BM25、融合和所选重排，不包含冷模型加载与文档索引建立；没有复用查询向量缓存。不能拿两条演示记忆的延迟代表真实语料。",
        f"本轮 CUDA 最大已分配张量显存 {latency['peak_cuda_allocated_bytes']/1024**3:.2f} GiB（不等于整机显卡占用或最低硬件要求）。",'',
        '## 接入与边界','',
        '- `examples/moyuan.learned.json` 可启用本地真实向量与固定重排；不自动加载语料训练策略。',
        '- `examples/moyuan.learned-evaluation.json` 显式启用本轮冻结路由；修改本机模型和策略路径后使用。策略是非商业语料实验产物，见 benchmarks/LEARNED_POLICY_NOTICE.md。',
        '- 真实安装 wheel 的服务测试已检查召回、身份隔离、遗忘、其他用户记忆保留和关闭模型。合成冒烟用例只验证接线，不混入质量分数。',
        '- 实测指标衡量“检索到标签引用的消息编号”，不是官方生成答案分数，不是第三方双盲，也不等于对私人聊天或事实整理质量的保证。',
        '- 查询和标签包含人工编写或标注流程；公开预训练污染无法排除；测试只有 12 个群。',
        '- 服务的上下文来自授权当前记忆，评测来自原始群聊。生产服务另有前 8 条、相关度、权重和 token 预算限制，不能将离线 Recall@10 当作完整服务召回率。',
        '- 原始语料中两个群共三个重复编号按编号合并全部不同正文；训练期间发现后修正，未打开测试标签、未更改划分或删掉测试问题。',
        '- 未改动线上 Hermes 或用户历史记忆库；原 2.2.1 源码包和 wheel 保持不变。', '',
        '## 可复核证据','',
        '- `benchmarks/real_memory_test.json`：测试指标、分层结果、区间和预测/策略/源码哈希。',
        '- `benchmarks/real_memory_protocol.json`：语料与划分指纹、预注册门槛和排除原因；不包含原文和问题。',
        '- `benchmarks/frozen_memory_policy.json`：测试前冻结的路由权重、模型版本、调参结果和源码指纹。',
        '- `benchmarks/real_memory_latency.json`、`benchmarks/real_memory_wheel_smoke.json`：实际模型运行证据。',
        '- 本机完整逐题预测、封存划分、原始数据位于 `D:/moyuan-next-20261116/runs` 与 `data`，不打入源代码包。',
        '- 全量回归与安装验证见根目录 `VERIFICATION.md`、`wheel-smoke.json`、`package-validation.json`。', '',
        '来源：[腾讯 GroupAssistBench](https://huggingface.co/datasets/tencent/GroupAssistBench)、[官方仓库](https://github.com/Tencent/GroupAssistBench)、[Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)、[Qwen3 Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)。']
    (PROJECT/'docs/REAL_MEMORY_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    readme=(PROJECT/'README.md').read_text(encoding='utf-8')
    readme=readme.replace('# 墨渊 2.3.0\n','# 墨渊 2.3.0\n\n真实中文语料封存结果、强基线对比与成本见 [docs/REAL_MEMORY_RESULTS.md](docs/REAL_MEMORY_RESULTS.md)。\n',1)
    (PROJECT/'README.md').write_text(readme,encoding='utf-8')
    (PROJECT/'RELEASE_NOTES.md').write_text('# 墨渊 2.3.0 发布说明\n\n新增真实本地模型检索、上下文召回与训练路由，并完成分组留出评测。\n\n'
        '实际能力和限制以 [真实语料结果](docs/REAL_MEMORY_RESULTS.md) 为准；启用步骤见 [模型接入](docs/LEARNED_MEMORY.md)。\n\n'
        '原始聊天、问题、标签、模型权重、运行环境及缓存不进入发布包。历史 GraphRAG / RAPTOR / ColBERT 证据保留，但不视为本轮重新执行。旧版 2.2.1 包保持不变。\n',encoding='utf-8')
    print(json.dumps({'promotion_gate_passed':report['promotion_gate_passed'],'delta':gain,'relative_percent':relative,'ci95':compare['ci95']}))

if __name__=='__main__':main()
