"""Write a Chinese results report, verify both products and collect the temporary directory."""
from pathlib import Path
from math import log2
from statistics import mean
import shutil
import sys
ROOT=Path(__file__).resolve().parent.parent
PREV=ROOT.parent/'Moyuan-KAG-Experiment-20261125'
sys.path.insert(0,str(PREV/'product'))
from experiment_common import SEAL,read,write,sha
LOG=ROOT/'logs'
def usage(p):
    files=[x for x in p.rglob('*') if x.is_file()]
    return {'files':len(files),'bytes':sum(x.stat().st_size for x in files)}
def main():
    results=read(LOG/'result.json');audit=read(LOG/'independent.json');install=read(LOG/'install.json');service=read(LOG/'hy4-zh.json')
    assert audit['metrics_recomputed'] and install['authorized_owner'] and install['existing_kag']
    kit=read(LOG/'kit.json')
    assert kit['offline_install_verified'] and kit['archive']==sha(ROOT/'product/墨渊-2.4.7-中文检索实验包.zip')
    profiles=read(LOG/'profiles-verified.json');final_plan=read(LOG/'profile-plan.json')
    assert profiles['group_fresh_equal']==24 and profiles['timeline_service']=='zh_hybrid' and profiles['installed_modules_only']
    assert profiles['kit_sha256']==final_plan['zip']==sha(ROOT/'product/墨渊-2.4.7-中文检索包.zip')
    zh=results['zh'];preset=results['selected'];g=results['gate']
    lines=['# 墨渊 2.4.7 中文长期记忆实验','',
           '交付的中文扩展为 0.1.1。普通中文和群聊保留原专家排序，个人时间线记忆库可以显式启用本次验证的时间检索。模式在建立记忆库时选定，不要求用户为每次提问切换。','',
           f'在独立开发的两个人物上比较四种中文重排预算，选出 {preset}。再对八个留出人物执行 160 道中文测试，按预定规则每人抽 20 道。语料为公开的合成个人记录，这八个人物也出现在上一轮，本轮测试排除了上一轮全部 192 个配对题号。另抽 16 个英文问题验证回归。','',
           '中文路径将提问时点和问题内容分开编码，用显式月份和日期补充候选，日期匹配仅提供软加权。对列举的多件事分别编码并交替保留证据，其他问题根据首位候选的一致性、明确日期和问题长度分配一次神经重排预算。各路线共用本地 Qwen3-Embedding-0.6B 与 Qwen3-Reranker-0.6B。','',
           '| 中文路线 | nDCG@10 | Recall@10 | 中位 ms | P95 ms | 平均神经重排条数 |','|---|---:|---:|---:|---:|---:|']
    for key,name in [('fixed16','固定 16 条'),('dynamic','原动态路由'),('candidate','中文候选')]:
        v=zh[key];lines.append(f'| {name} | {v["ndcg"]:.4f} | {v["recall"]:.4f} | {v["p50"]:.1f} | {v["p95"]:.1f} | {v["pairs"]:.2f} |')
    lo,hi=results['ci95'];e=results['english_top10_equal']
    ablation=read(LOG/'ablation.json')
    assert ablation['n']==160 and sha(LOG/'ablation-rankings.json')==ablation['rankings_sha256']
    rows=read(LOG/'ablation-rankings.json');gold=read(SEAL/'test_zh.gold.json')
    assert {r['id'] for r in rows}==set(read(LOG/'protocol.json')['sample']['zh'])
    discounts=[1/log2(i+2) for i in range(10)]
    for arm,expected in ablation['results'].items():
        ndcg=[];recall=[]
        for r in rows:
            want=set(gold[r['id']]);found=r[arm]
            ndcg.append(sum(d for d,i in zip(discounts,found) if i in want)/sum(discounts[:len(want)]))
            recall.append(len(set(found)&want)/len(want))
        assert abs(mean(ndcg)-expected['ndcg'])<1e-12 and abs(mean(recall)-expected['recall'])<1e-12
    label=lambda value:'达标' if value else '未达标'
    lines+=['',f'中文候选相对固定 16 条的 nDCG 差值为 {results["delta_vs_fixed16"]:+.4f}，按八个人物配对重采样 10,000 次，95% 区间为 [{lo:+.4f}, {hi:+.4f}]。',
            f'逐项判定为排序质量{label(g["ndcg"])}，召回保持{label(g["recall"])}，中位数 ≤80 ms {label(g["median"])}，P95 ≤250 ms {label(g["p95"])}。英文回归有 {e[0]}/{e[1]} 个问题的前十排序与原版完全相同。当前核验的主版本为 2.4.7。','',
            '检索计时包括问题编码、候选召回、排序和 GPU 同步，每题各路线运行一次，轮换执行顺序。文档向量在内存中构建。排除建库、冷启动、宿主快照、网络和答案生成。八个人物与单机单轮测量限制了可推广性。','',
            '封存测试由评测器预先限定同一人物、提问日前的可见记录。MemoryService 集成验证的是当前授权快照与当前修订。复现历史某日的可见性时，由调用方提供该日允许检索的记录；提问里的日期用于相关性排序。','',
            '## 和普通混合检索比较','',
            '选完开发参数后、打开中文盲测答案前，另行登记两个对照。每个对照使用相同的 160 题、可见文档和嵌入模型。这里比较检索质量。','',
            '| 对照 | nDCG@10 | Recall@10 | 中文候选的 nDCG 增益 | 人物配对 95% 区间 |','|---|---:|---:|---:|---|']
    for key,name in [('ordinary','原版 BM25 + 向量'),('clean_single','去掉提问时点，关闭日期与分项召回')]:
        v=ablation['results'][key]
        lines.append(f'| {name} | {v["ndcg"]:.4f} | {v["recall"]:.4f} | {v["candidate_minus_baseline"]:+.4f} | [{v["ci95"][0]:+.4f}, {v["ci95"][1]:+.4f}] |')
    best={r['id']:r['candidate']['ids'] for f in LOG.glob('blind-*.json') for r in read(f)}
    lines+=['','逐类对照使用同一批题，表内增益相对只清理提问时间的版本，各类别互斥。','',
            '| 问题类型 | 题数 | 中文候选 nDCG@10 | 增益 |','|---|---:|---:|---:|']
    for name,group in [('枚举多件事',[r for r in rows if r['list_query']]),
                       ('含可解析日期或月份',[r for r in rows if not r['list_query'] and r['explicit_time']]),
                       ('其余问题',[r for r in rows if not r['list_query'] and not r['explicit_time']])]:
        if not group:continue
        def quality(r,got):
            want=set(gold[r['id']]);return sum(d for d,i in zip(discounts,got) if i in want)/sum(discounts[:len(want)])
        top=mean(quality(r,best[r['id']]) for r in group)
        delta=top-mean(quality(r,r['clean_single']) for r in group)
        lines.append(f'| {name} | {len(group)} | {top:.4f} | {delta:+.4f} |')
    if preset=='hybrid':
        lines+=['','开发集选中的配置保留真实 Qwen 向量模型，中文检索按单题或枚举分项选择召回方式，神经重排预算为零。','']
    chat=read(LOG/'group-result.json');assert chat['rankings']==sha(LOG/'group-rankings.json') and chat['local_only']
    lines+=['## 真实中文群聊回归','',
            f'GroupAssistBench 作者发布的匿名中文群聊，本轮从历史评测的 {chat["groups"]} 个群各抽 6 题，共 {chat["n"]} 题。比较任务为找回被标注的会话轮次。所有推理都在本地执行；交付目录仅保存题号、证据编号、耗时和指标。这批数据用于迁移回归。[GroupAssistBench 数据集](https://huggingface.co/datasets/tencent/GroupAssistBench)','',
            '| 路线 | nDCG@10 | Recall@10 |','|---|---:|---:|']
    for arm,name in [('fixed16','固定 16 条'),('dynamic','原动态'),('candidate','中文候选')]:
        metric=chat['measures'][arm]
        lines.append(f'| {name} | {metric["ndcg"]:.4f} | {metric["recall"]:.4f} |')
    comp=chat['candidate_differences']['dynamic'];lo2,hi2=comp['ci95']
    lines+=['',f'直接对群聊启用个人时间线候选，相对原动态路由的 nDCG 差为 {comp["delta"]:+.4f}，按群聊配对重采样的 95% 区间为 [{lo2:+.4f}, {hi2:+.4f}]。','',
            f'据此在交付包中将普通记忆库和群聊默认连到原检索工厂。另从尚有余题的 {profiles["group_count"]} 个群按固定顺序和题号哈希抽取 {profiles["group_fresh_equal"]} 道，与上述 72 题互斥。使用实际安装的扩展和原工厂分别检索，24 / 24 题的前十证据编号及顺序完全相同。个人时间线配置另外通过真实 MemoryService 检索、用户隔离和遗忘验证。','',
            '## 中文回答','',
            f'通过 OpenCode 官方服务请求 hy4-flash-free，预定 16 题，收到 {service["valid"]} / {service["unique_requests_planned"]} 个不同证据输入的可解析答案。']
    if service['error']:
        err=service['error']
        lines.append(f'第 {service["valid"]+1} 个请求遇到 {err.get("http",err.get("type","错误"))} 后停止，服务说明为 {err["reason"]}。')
    if not service['valid']:lines.append('回答准确率、引用正确率和生成延迟待验证。')
    lines+=['','## 安装和复核','',
            'product/墨渊-2.4.7-中文检索包.zip 内含 2.4.7 宿主、KAG 扩展、中文检索扩展 0.1.1 和安装说明。三个 wheel 已在空目标目录离线安装，并验证实际导入路径。运行环境、Qwen 权重和原排序策略沿用本地资产。','',
            f'从 moyuan_chinese_memory 导入 ChineseMemoryFactory。普通库调用 from_config(config)，群聊可显式指定 memory_profile="group_chat"。带日期的个人记忆调用 from_config(config, memory_profile="personal_timeline")，该路径采用开发集选出的 {preset}。随后将工厂传给 MemoryService。安装包内附示例，product/profile_verify.py 为真实验证入口。','',
            '抽题与门槛见 logs/protocol.json，开发结果见 logs/selected.json，盲测与独立复算见 logs/result.json 和 logs/independent.json，模型响应状态见 logs/hy4-zh.json。[LifeBench v2 数据集](https://huggingface.co/datasets/C1754955896/Lifebenchv2.0) · [OpenCode 官方模型表](https://opencode.ai/docs/console/models/)','']
    report=ROOT/'中文实验报告.md'
    with report.open('x',encoding='utf8') as out:out.write('\n'.join(lines))
    tmp=ROOT/'scratch'
    assert ROOT.resolve()==Path('E:/Moyuan-ZH-Experiment-20261125').resolve() and tmp.resolve().parent==ROOT.resolve() and not tmp.is_symlink()
    discarded={'墨渊-2.4.7-中文检索实验包.zip':kit['archive'],'moyuan_chinese_memory-0.1.0-py3-none-any.whl':install['wheel']}
    superseded=tmp/'superseded';superseded.mkdir()
    for name,digest in discarded.items():
        source=ROOT/'product'/name;destination=superseded/name
        assert source.resolve().parent==(ROOT/'product').resolve() and destination.resolve().parent==superseded.resolve() and sha(source)==digest
        source.rename(destination)
    assert not any(p.stat(follow_symlinks=False).st_file_attributes&1024 for p in tmp.rglob('*'))
    removed=usage(tmp);shutil.rmtree(tmp);assert not tmp.exists()
    write(LOG/'cleanup.json',{'removed_scratch':removed,'scratch_absent':True,'document_matrices':'memory only'})
    manifest={p.relative_to(ROOT).as_posix():sha(p) for p in ROOT.rglob('*') if p.is_file()}
    write(ROOT/'SHA256SUMS.json',manifest)
    assert all(sha(ROOT/k)==v for k,v in read(ROOT/'SHA256SUMS.json').items());print(usage(ROOT))
if __name__=='__main__':main()

