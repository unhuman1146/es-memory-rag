"""Render a self-contained experiment report from validated logs."""
from experiment_common import ROOT,LOG,read
def main():
    src=read(LOG/'retrieval-results.json');audit=read(LOG/'independent-audit.json');svc=read(LOG/'service.json')
    provider=read(LOG/'provider-final.json');ds=src['diagnostic']
    gates={arm:(all(src['zh']['gates'][arm].values())
                and src['en']['gates'][arm]['better_fixed16']
                and src['en']['gates'][arm]['latency']) for arm in ('kag','kag_cap')}
    names={'fixed16':'固定 16 条','dynamic':'原动态路由','kag':'动态 + KAG','kag_cap':'动态 + KAG + 英文预算限制'}
    lines=['# 墨渊 2.4.7 检索与 OpenCode 实验','',
           '宿主为现有 2.4.7。使用 2.4.2 已冻结的专家排序参数，对每个问题分别执行四次检索。代码通过单独的宿主工厂显式启用。','',
           '## 新封存集结果','',
           'LifeBench v2 的八个留出虚构人物。语料来自公开的合成个人生活记录，英文来自配套译本。语料与人物划分在 11 月 17 日封存，本轮在 11 月 25 日开测前按配对题 ID 哈希为每人抽定 24 道。中英文各 192 题，使用相同的人物和题号。每题只允许检索同一人物、提问日前的记录。筛选仅包含有可映射证据的问题，公开集上的拒答准确率仍待测量。','',
           '| 语言 | 路线 | nDCG@10 | Recall@10 | 中位 ms | P95 ms | 平均重排条数 | 证明命中 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for l in ('zh','en'):
        for arm,name in names.items():
            v=src[l]['arms'][arm]
            lines.append(f'| {l} | {name} | {v["ndcg"]:.4f} | {v["recall"]:.4f} | {v["p50_ms"]:.1f} | {v["p95_ms"]:.1f} | {v["mean_pairs"]:.2f} | {v["proofs"]} |')
    lines+=['','同一台 RTX 5070 Ti Laptop GPU，文档索引和模型已预热。每题每种路线各一次，按预定顺序均衡轮换，包括单条查询编码。排除文档编码、建库、宿主快照、冷启动和答案生成。英文 P95 的降幅仅对应本机与本次问题分布。','']
    for l in ('zh','en'):
        for arm in ('kag','kag_cap'):
            d=src[l]['comparisons'][arm+'-fixed16']
            lines.append(f'- {l} {names[arm]} 相对固定 16 条的 nDCG 差 {d["delta"]:+.4f}，按人物配对重采样的 95% 区间 [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}]。')
    passed=lambda arm:'通过' if gates[arm] else '未通过'
    lo,hi=audit['descriptive_en_p95_reduction_interval']
    english=audit['route_counts']['en']['dynamic']
    chinese=audit['route_counts']['zh']['dynamic']
    cheap=sum(n for route,n in chinese.items() if not route.startswith('probe'))
    lines+=['',f'动态 + KAG {passed("kag")}联合门槛，另加英文预算限制的路线{passed("kag_cap")}。',
           f'英文原路由有 {english.get("probe24_fused",0)} / 192 题选择 24 条融合重排，因而这批题无法证明逐题切换优于固定使用该路线。中文原路由有 {cheap} / 192 题跳过神经重排。','',
           f'作为补充，用八个人物进行 2,000 次配对重采样后，英文预算路线相对原动态路由的 P95 降幅区间为 [{lo:+.1%}, {hi:+.1%}]。这个描述性区间反映人物抽样差异，单机时延测量只进行了一轮。','',
           f'在全部 384 个公开问题中，动态 + KAG 与原动态路由有 {audit["same_normal_top10_dynamic_kag"]} 个前十排序完全一致。检索质量按有标签证据的位置和召回计算。统计区间按八个人物成组重采样，跨人物推广的精度有限。','',
           '预先约定两种语言的 nDCG@10 都要超过固定 16 条，且人物配对区间下限为正。中文相对原动态路由最多允许损失 0.005 nDCG 和 0.01 Recall，中文中位数和 P95 门槛为 80 / 250 ms。英文 P95 至少下降 20%。详见 logs/retrieval-results.json。','',
           '## 关系证据诊断','',
           '独立构造 112 次双语查询，条件为完整模板、改写、缺失、冲突、否定、未来记录、跨人记录。每类 16 次。每组有词面相近的干扰项，英文与中文共享构造模式。完整证据数表示前两条同时包含两跳所需原文。','',
           '| 类别 | 固定16 完整@2 | 原动态 完整@2 | 加 KAG 完整@2 | 加 KAG 断言 | 加 KAG 空结果 |','|---|---:|---:|---:|---:|---:|']
    for k in ds:
        v=ds[k];has=k in ('complete','paraphrase')
        val=lambda arm:str(v[arm]['full_at2']) if has else '—'
        lines.append(f'| {k} | {val("fixed16")} | {val("dynamic")} | {val("kag")} | {v["kag"]["proofs"]} | {v["kag"]["empty"]} |')
    lines+=['','## 回答层与安装验证','',f'指定模型 opencode/hy4-flash-free，官方 CLI 1.19.6，最终可用性记录为 {provider["status"]}。']
    if (LOG/'reader-committed.json').exists():
        c=read(LOG/'reader-committed.json')
        lines.append(f'模型得到 {len(c["outputs"])} / {c["requested_unique"]} 个不同证据输入的可解析输出。相同问题和相同证据只请求一次。逐项输出和配对关系见 logs/reader-committed.json。')
        if (LOG/'reader-results.json').exists():lines.append('引用召回、严格答案匹配及拒答统计见 logs/reader-results.json。严格字符串匹配可能低估同义答案。')
    else:lines.append('服务返回免费额度限制，回答、引用和生成延迟均无可报告的有效测量。')
    lines+=['',f'独立复算覆盖 {audit["rows"]} 次查询、{audit["arms"]} 条路线，重新核对授权范围、提问时间、nDCG、Recall 和 P95。真实 MemoryService 检查双语来源回执、遗忘、用户隔离、否定和神经模型调用，记录在 logs/service.json。','',
           '## 接入与复验','',
           '在装有 moyuan-memory 2.4.7 的环境，运行 `python -m pip install --no-deps ./product/moyuan_kag_preview-0.1.0-py3-none-any.whl` 安装可选扩展。通过 KagLearnedFactory.from_config 提供本地模型目录和原冻结策略。将该工厂传给实验 profile 的 MemoryService(adapter_factory=factory, erasure_backend_id="local:kag-experiment")。如需测试英文 16 条预算，在第一次搜索前调用 factory.enable_english_cap()。完整示例见 product/verify_service.py。','',
           '数据来自 [LifeBench v2](https://huggingface.co/datasets/C1754955896/Lifebenchv2.0)。模型名称和端点见 [OpenCode 官方模型表](https://opencode.ai/docs/console/models/)。','',
           '本轮借用 KAG 的两个设计：用明确关系把问题分成两跳，并让每一跳能回查证据原文。可安装扩展目前识别项目负责人和工作城市；更广的实体关系和自由表述仍交给墨渊原排序器。[KAG 论文](https://arxiv.org/abs/2409.13731) · [OpenSPG/KAG 源码](https://github.com/OpenSPG/KAG)','']
    out=ROOT/'实验报告.md'
    if out.exists():raise FileExistsError(out)
    out.write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':main()

