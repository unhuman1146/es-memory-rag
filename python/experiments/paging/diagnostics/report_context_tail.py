"""Render the latency report from the retained, untrimmed raw samples."""
import csv
import hashlib
import json
import re
from collections import Counter
from statistics import mean, median
from context_tail_study import OLD, NEW, REPORT, attribution, stats


def load(name):
    return json.loads((REPORT/name).read_text(encoding='utf8'))


def summary(data, version, batch=None, field='runs'):
    return stats([t for r in data[field] if r['version']==version and (batch is None or r['batch']==batch) for t in r['samples']])


def main():
    final = load('context-tail-verification.json')
    pre = load('context-tail-preflight.json')
    historical = load('context-hotpath-data.json')
    traces = load('context-tail-replay.json')
    oldtrace = [r for run in traces for r in run]
    newtrace = [r for run in load('context-tail-new-replay.json') for r in run]
    pairs = [p for run in load('context-tail-layout-pairs.json') for p in run]
    with (REPORT/'context-tail-98.csv').open(encoding='utf-8-sig',newline='') as stream:
        prior = list(csv.DictReader(stream))
    original = [float(r['total_ms']) for r in prior]
    assert original == [t for r in historical['runs'] if r['version']==OLD for t in r['samples'] if t>1]
    hist = stats(original)
    subdivisions = [sum(1<t<=1.1 for t in original),sum(1.1<t<=1.2 for t in original),
                    sum(1.2<t<=2 for t in original),sum(t>2 for t in original)]
    base = summary(final,OLD)
    new = summary(final,NEW)
    s = ['# Python context() 的 1 ms 尾延迟','',
         f"在 Windows 本地词面检索、暖库、单线程、一次命中一条记忆的条件下，同场旧版 P95 为 {base['p95']:.3f} ms，"
         f"新版为 {new['p95']:.3f} ms。两版各 {new['n']} 次无插桩调用。每次从公开 context() 入口计到返回，含权限检查和同步提交。",'',
         '## 上次记录的 98 次','',
         f"原始 720 次中有 {len(prior)} 次严格大于 1 ms。按原轮次分别为 "
         + '、'.join(str(v) for v in Counter(r['run'] for r in prior).values())
         + f" 次。慢调用中位数 {hist['p50']:.3f} ms，组内 P95 为 {hist['p95']:.3f} ms，最大 {hist['maximum']:.3f} ms。"
         '历史文件记录了每次总耗时，分段数据来自另一次测试且只保存了汇总。逐条可恢复到轮次、位置和总耗时。','',
         '|历史整次耗时（ms）|(1, 1.1]|(1.1, 1.2]|(1.2, 2]|大于 2|','|---|---:|---:|---:|---:|',
         '|调用数|'+'|'.join(map(str,subdivisions))+'|','',
         '## 同工况逐次重测','',
         '独立安装原 ctxreuse.2。沿用同一查询、数据库、6 种生命周期对照顺序以及每段前 2 次预热，再取 6 个进程各 120 个正常路径样本。'
         '每条样本记录互斥阶段，合计与整次耗时相等。插桩发生在独立实验中。','']
    fast = [r for r in oldtrace if r['total']<=1]
    near = [r for r in oldtrace if 1<r['total']<=2]
    extreme = [r for r in oldtrace if r['total']>2]
    detail = attribution([[r for r in oldtrace if r['total']<=2]])
    full = attribution(traces)
    s += [f'720 次中，{len(fast)} 次在 1 ms 以内，{len(near)} 次介于 1 至 2 ms，{len(extreme)} 次大于 2 ms。'
          '下表的三组耗时各取中位数。最后一列先算 1 至 2 ms 组与 1 ms 以内组的阶段均值之差，再除以整次均值之差。','',
          '|阶段|≤1 ms 组（ms）|1 至 2 ms 组（ms）|>2 ms 组（ms）|1 至 2 ms 组增加耗时占比|','|---|---:|---:|---:|---:|']
    names = {'lock_and_entry':'身份、取锁与借用连接','state_and_setup':'状态、删除任务与检索准备',
             'authority':'权限与注入策略判断','retrieval_render':'其余检索、预算与渲染',
             'receipt_prepare_sql':'准备回执及执行写入和过期清理','sync_commit':'回执同步提交',
             'after_commit':'组装结果、读取待处理条数与解锁','total':'整次调用'}
    for key,label in names.items():
        cells = [f'{median(r[key] for r in group):.3f}' if group else '—' for group in (fast,near,extreme)]
        pct = f"{detail['phases'][key]['share']:.1%}" if key!='total' else '100%'
        s.append(f"|{label}|"+'|'.join(cells)+f'|{pct}|')
    s += ['',f"相对快组各阶段的中位数，{full['phases']['sync_commit']['largest_excess']}/{full['slow']} 次慢调用的最大增量在同步提交段。"
          '提交段从 SQLite 事务退出开始计到返回，包含操作系统等待。上述归因对应新采集的逐次样本。','',
          '## 最终安装包的无插桩验收','',
          f"Python {final['python']}，SQLite {final['sqlite']}，D 盘磁盘库。两批各做 6 轮 × 120 次／版本。第二批反转第一批的版本顺序。"
          '合并全部样本后取最近秩 P95、P99，另列最大值。每轮还核对包含其他对照和预热的 396 张回执、库结构与记忆修订号。','',
          '|批次|版本|调用数|P50（ms）|P95（ms）|P99（ms）|最大值（ms）|>1 ms|','|---|---|---:|---:|---:|---:|---:|---:|']
    for batch in (1,2,None):
        for v in (OLD,NEW):
            a=summary(final,v,batch)
            s.append(f"|{batch or '合计'}|{v}|{a['n']}|{a['p50']:.3f}|{a['p95']:.3f}|{a['p99']:.3f}|{a['maximum']:.3f}|{a['over']}|")
    rr = [stats(r['samples'])['p95'] for r in final['runs'] if r['version']==NEW]
    s += ['',f"新版独立进程的 12 个 P95 范围为 {min(rr):.3f} 至 {max(rr):.3f} ms，其中 {sum(p<=1 for p in rr)} 轮低于或等于 1 ms。"
          f"一次命中八条记忆的补测每版 270 次，P95 从 {summary(final,OLD,field='multiple')['p95']:.3f} 降至 {summary(final,NEW,field='multiple')['p95']:.3f} ms。",'']
    pre2=summary(pre,NEW)
    long_runs = [r for r in final['runs'] if r['version']==NEW and max(r['samples'])>10]
    spikes = [x for r in long_runs for x in r['samples'] if x>10]
    new_slow = [r for r in newtrace if r['total']>1]
    s += [f"补充自定义表名的启动兼容处理前，也按相同顺序完成过两批。该构建的合并 P95 为 {pre2['p95']:.3f} ms，"
          f"最大 {pre2['maximum']:.3f} ms。此批原始记录保存在 context-tail-preflight.json；上表只用最终构建。",'',
          '## 超过 10 ms 的停顿与相邻请求对照','',
          f"最终的无插桩新版样本中有 {len(spikes)} 次大于 10 ms，集中在 {len(long_runs)} 个独立进程。"
          f"正式 P99 从旧版 {base['p99']:.3f} 升至新版 {new['p99']:.3f} ms。另一次给新版逐次打点的 720 次调用中，"
          f"{len(new_slow)} 次超过 1 ms，{sum(r['sync_commit']>10 for r in newtrace)} 次仅提交段就超过 10 ms。",'',
          '为检查表布局的影响，另起 6 个进程，每个进程持有两个独立数据库，使用同一个新版 Python 安装包。'
          '每轮 240 对相邻调用，旧、新布局先后各占一半，固定种子打乱次序。每次登记完整调用和同步提交耗时。'
          '旧布局通过只读视图保留。两库仍逐次签发唯一回执并独立同步。','',
          '|同一新版代码、不同回执表|次数|P95（ms）|P99（ms）|最大值（ms）|仅提交就超过 2 ms|','|---|---:|---:|---:|---:|---:|']
    for key,label in [('rowid','行号表和独立主键索引'),('without','主键直接存储')]:
        records=[p[key] for p in pairs]
        pair_stats=stats([r['total'] for r in records])
        s.append(f"|{label}|{pair_stats['n']}|{pair_stats['p95']:.3f}|{pair_stats['p99']:.3f}|{pair_stats['maximum']:.3f}|{sum(r['commit']>2 for r in records)}|")
    s += ['','相邻请求对照中两组 P99 接近。原版本的逐次重测也出现过二十多毫秒的提交等待。现有观测可以定位提交阶段，仍不足以把长停顿归因给某一种表布局或特定磁盘设备。','',
          '## 写入、权限与兼容性','']
    frames = {v:final['frames'][v]['frames'] for v in (OLD,NEW)}
    calls=final['profiles'][NEW]['calls']
    case_count=sum(int(re.search(r'Ran (\d+) tests?',log).group(1)) for log in final['tests'].values())
    s += [f"- SQLite 的 WAL 和 synchronous=FULL 全程启用。每次调用仍写入唯一回执、同步清理过期项并提交。"
          f"在单独的 32 次顺序测试中，回执表改用 WITHOUT ROWID 后，每次提交追加的 WAL 页帧中位数从 "
          f"{median(frames[OLD]):.0f} 降至 {median(frames[NEW]):.0f}。页大小 {final['frames'][NEW]['page_bytes']} 字节。"
          f"两版 32 次提交累计分别追加 {sum(frames[OLD])} 和 {sum(frames[NEW])} 帧。",
          f"- 两版均进行了 {calls['authorized_row']} 次授权行检查、{calls['MemoryEngine.injection_allowed']} 次注入策略判断和 "
          f"{calls['ChatPath._authority_batch']} 次批次复核。单命中和多命中返回文本摘要一致。",
          '- 每次本地事务复用已解析的情绪字段，按当前时间、请求类型和权限重新判定；本连接写入后恢复逐次读取。'
          '本地词面检索只读所需列，短汉字查询按分词器的单字规则匹配，混合文本继续走通用分词。Unicode 预算计数保持逐码点的原有结果。',
          '- 标准旧回执表在打开时用单个写事务迁移。临时库实测旧版签发、升级后确认、旧版再次读取和确认。'
          '回执 ID、归属、时间、内容、已确认标记逐行核对。自定义依赖表或含旧式 NULL 主键的库继续使用原布局。实际业务库未参与本轮迁移测试。',
          f"- 最终安装包通过 {case_count} 项回归及跨版本验收。覆盖中途撤权、回执事务失败、迁移中断回滚、旧进程互斥、Unicode 查询与预算一致性。"
          '旧删除用例沿用与样例事件对齐的固定时钟。','',
          '## 复核材料','',
          '同目录下 context-tail-98.csv 保存原来的 98 条，context-tail-replay.json 和 context-tail-new-replay.json 分别是旧、新版逐条分段记录。'
          'context-tail-verification.json 保存最终安装包的全部无插桩样本、功能测试日志、WAL 页帧、跨版本记录和文本摘要。相邻对照样本在 context-tail-layout-pairs.json。','',
          '从 D 盘实验目录复测可依次执行以下命令。','',
          '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\context_tail_study.py',
          '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\verify_context_tail.py',
          '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\check_tail_layout_pairs.py',
          '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\report_context_tail.py','']
    for v,digest in final['hashes'].items():
        s.append(f'- {v} 安装包 SHA-256 为 {digest}')
    s.append('- 原始 720 次数据文件 SHA-256 为 '+hashlib.sha256((REPORT/'context-hotpath-data.json').read_bytes()).hexdigest())
    (REPORT/'context-tail.md').write_text('\n'.join(s)+'\n',encoding='utf8')
    print('historical bins',subdivisions,'slow',hist)
    print('new process P95',rr,'new trace n>1',sum(r['total']>1 for r in newtrace),'tests',case_count)
    print('ordinary attribution',detail,'actual',base,new)


if __name__=='__main__':
    main()
