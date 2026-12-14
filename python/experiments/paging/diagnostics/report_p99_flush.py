"""Build the Chinese report from historical totals, fresh VFS traces and held-out samples."""
import csv
import hashlib
import json
import math
import random
from collections import Counter
from statistics import median
from context_tail_study import OLD,NEW,ROOT,TMP,REPORT,quantile,stats
from summarize_p99_io import read,describe


def load(name):
    return json.loads((REPORT/name).read_text(encoding='utf8'))


def readings(data,arm,batch=None):
    return [t for row in data['runs'] if row['arm']==arm and (batch is None or row['batch']==batch) for t in row['samples']]


def block_interval(data):
    # Resample complete randomized blocks within each batch, preserving adjacent version comparisons.
    batches=sorted({r['batch'] for r in data['runs']})
    blocks={}
    for r in data['runs']:
        blocks.setdefault((r['batch'],r['block']),{})[r['arm']]=r['samples']
    group=[[k for k in blocks if k[0]==b] for b in batches]
    rng=random.Random(219010)
    deltas=[]
    for _ in range(1200):
        keys=[rng.choice(part) for part in group for _ in part]
        p={arm:quantile([t for k in keys for t in blocks[k][arm]],.99) for arm in ('default','reserve')}
        deltas.append(p['reserve']-p['default'])
    return [quantile(deltas,.025),quantile(deltas,.975)]


def main():
    data=load('context-p99-holdout.json')
    screen=load('context-p99-screen.json')
    tests=load('context-p99-tests.json')
    traces=read('context-p99-disk-natural.json.gz')
    all_r=[r for b in traces for r in b['samples']]
    long=[]
    for i,b in enumerate(traces,1):
        for j,r in enumerate(b['samples'],1):
            if r['total']>10:
                cy=r['disk'][0]
                long.append(dict(run=i,workload=b['mode'],sample=j,total_ms=r['total'],commit_ms=r['commit'],
                    wal_flush_ms=r['times']['wal.FlushFileBuffers'],wal_write_ms=r['times']['wal.WriteFile'],
                    wal_flush_count=r['counts']['wal.FlushFileBuffers'],db_flush_count=r['counts'].get('db.FlushFileBuffers',0),
                    sqlite_sleep_count=r['counts'].get('Sleep',0),growth_bytes=r['wal_growth'],
                    wal_written_bytes=r['wal_bytes'],disk_writes=cy['writes'],disk_write_bytes=cy['write_bytes'],
                    disk_write_ms=cy['write_ms'],disk_idle_ms=cy['idle_ms'],queue_before=cy['queue_before'],queue_after=cy['queue_after']))
    fields=('run workload sample total_ms commit_ms wal_flush_ms wal_write_ms wal_flush_count db_flush_count '
            'sqlite_sleep_count growth_bytes wal_written_bytes disk_writes disk_write_bytes disk_write_ms '
            'disk_idle_ms queue_before queue_after').split()
    with (REPORT/'context-p99-reproduced-flushes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(long)
    a,b=(describe(x) if x else {} for x in ([r for r in all_r if r['total']<=1],[r for r in all_r if r['total']>10]))
    labels={'previous':'ctxreuse.2','default':'ctxreuse.3 默认','reserve':'ctxreuse.3，预留 2 MiB','checkpoint8':'ctxreuse.3，每 8 页做检查点'}
    cand=stats(readings(data,'reserve'))
    baseline=stats(readings(data,'default'))
    s=['# Python context() 的 P99 与 Windows 同步刷盘','',
       f"独立复测中，现有 ctxreuse.3 默认配置的 P99 为 {baseline['p99']:.4f} ms，P95 为 {baseline['p95']:.4f} ms，共 {baseline['n']} 次无插桩调用。"
       '另用独立运行记录 WAL 句柄的 Windows FlushFileBuffers 等待。所有墨渊对照均保留权限检查、唯一回执与返回前的同步提交。','',
       '## 上次的 22 次','',
       '原始日志保存了总耗时。新版第 5 个独立进程的第 53 至 60 个样本连续 8 次超过 10 ms，第 8 个进程的第 101 至 114 个样本连续 14 次超过 10 ms。'
       '占 1,440 次中的 1.53%。按最近秩定义，P99 是从慢到快第 15 个样本，落入了这一簇。旧版同场 1,440 次中超过 10 ms 的数量为 0。逐条位置与耗时在 context-p99-original-22.csv。','',
       '## 现场复现','',
       '使用 Python 3.11.9 自带的 SQLite 3.45.1，通过 win32 VFS 的系统调用接口，在独立测试进程中计时原始 WriteFile、FlushFileBuffers、锁和等待函数。'
       '每次都转发真实系统调用，记录返回码并按句柄区分主库、WAL 和共享内存。所有输出来自 D 盘临时测试库。'
       '物理磁盘计数器在刷盘前后通过只读句柄取差。D 和 C 共享同一块 NVMe SSD。'
       '分段样本单独采集，无插桩验收单独运行。接口说明见 [SQLite VFS](https://www.sqlite.org/c3ref/vfs.html)、'
       '[Windows FlushFileBuffers](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-flushfilebuffers) 和 '
       '[磁盘计数器](https://learn.microsoft.com/en-us/windows/win32/api/winioctl/ns-winioctl-disk_performance)。','',
       '|逐次观测工况|调用数|超过 10 ms|最大值（ms）|','|---|---:|---:|---:|']
    first=load(f'context-p99-win-io-{NEW}.json')
    ft=[r['total'] for run in first for r in run['samples']]
    s.append(f"|原探针，首批 Win32 函数计时|{len(ft)}|{sum(t>10 for t in ft)}|{max(ft):.3f}|")
    for mode,n in [('original','原探针，另加磁盘计数器'),('continuous','连续热调用，另加磁盘计数器')]:
        rr=[r['total'] for run in traces if run['mode']==mode for r in run['samples']]
        s.append(f"|{n}|{len(rr)}|{sum(t>10 for t in rr)}|{max(rr):.3f}|")
    s+=['',f"加磁盘计数器的 {len(all_r)} 次中，共复现 {len(long)} 次超过 10 ms。表内是同一组请求的各列中位数。",'',
       '|指标|≤1 ms 的调用|>10 ms 的调用|','|---|---:|---:|']
    for key,label in [('n','样本数'),('total','整次调用（ms）'),('commit','SQLite 提交（ms）'),('write','WAL WriteFile 合计（ms）'),
                      ('flush','WAL FlushFileBuffers（ms）'),('share','刷盘占本次调用'),('disk_writes','同期整盘完成写入次数'),
                      ('disk_bytes','同期整盘完成写入字节数'),('disk_write_ms','同期整盘写 I/O 累计时间（ms）'),
                      ('disk_idle_ms','同期整盘空闲时间（ms）')]:
        fmt='.1%' if key=='share' else ',.0f' if key in ('n','disk_writes','disk_bytes') else '.3f'
        cells=[format(group[key],fmt) if key in group else '—' for group in (a,b)]
        s.append(f'|{label}|{cells[0]}|{cells[1]}|')
    matched=sum(r['wal_flush_count']==1 and r['wal_flush_ms']>10 for r in long)
    r=next((x for x in long if x['workload']=='original'),None)
    example=(f"其中一笔原探针调用总耗时 {r['total_ms']:.3f} ms，WAL 写入 {r['wal_written_bytes']:,} 字节耗时 "
             f"{r['wal_write_ms']:.3f} ms，随后刷盘耗时 {r['wal_flush_ms']:.3f} ms。" if r else '')
    s+=['',f"长停顿中有 {matched}/{len(long)} 笔在单次 WAL 刷盘中超过 10 ms，这组提交区间内观测到的主库刷盘、"
        f"SQLite Sleep 和失败的被跟踪 I/O 分别为 {b.get('db_flush',0)}、{b.get('sleep',0)}、{b.get('failed',0)} 次。"+example+
        '磁盘计数涵盖整个物理设备，写请求可并行，累计时间可能超过墙钟时间。当前观测能定位到同步存储路径，无法区分某个进程、过滤驱动、控制器固件或闪存内部操作。','',
        '## 独立普通文件与相邻数据库对照','',
        '普通文件绕开 SQLite 与墨渊。每对随机安排先后，均写入 24 字节头和 4,096 字节内容，逐次调用 Windows FlushFileBuffers。'
        '固定长度文件反复覆盖已写满的区域，另一文件持续追加。每种各 6,144 次。','',
        '|同盘普通文件|刷盘 P99（ms）|最长刷盘（ms）|刷盘超过 10 ms|','|---|---:|---:|---:|']
    native=[r for run in read('context-p99-native-files.json.gz') for r in run]
    for n,label in [('extend','追加'),('reuse','固定长度覆盖')]:
        x=[r[2] for r in native if r[0]==n]
        s.append(f'|{label}|{quantile(x,.99):.3f}|{max(x):.3f}|{sum(t>10 for t in x)}|')
    pairs=read('context-p99-allocation-pairs.json.gz')
    s+=['','两个相邻墨渊调用使用同一 Python 版本和同一物理盘，分别写两个临时数据库，平衡随机先后次序。'
        '一侧在写事务中给 WAL 预留 2 MiB 的 NTFS 分配空间，核对逻辑文件长度保持不变，并验证到本轮结束分配仍然有效。'
        '每次正常走完整权限与回执路径，测量中每次均观察到一次真实的 WAL 刷盘。','',
        '|相邻对照|每组调用数|整次 P99（ms）|最长（ms）|刷盘超过 10 ms|','|---|---:|---:|---:|---:|']
    for mode in ('default','reserve'):
        g=[p[mode] for run in pairs for p in run['pairs']]
        s.append(f"|{labels[mode]}|{len(g)}|{quantile([r[0] for r in g],.99):.3f}|{max(r[0] for r in g):.3f}|{sum(r[2]>10 for r in g)}|")
    s+=['','## 优化初筛与无插桩验收','',
        '在 6 种排列中分别测试默认配置、预留分配空间和将自动检查点阈值从默认 1,000 页调到 8 页。预留操作随该引擎首次本地写事务执行，后续热调用继续独立同步。'
        '本表沿用原探针的计时口径，统计已完成建库和预热的请求。','',
        '|初筛，各 720 次|P95（ms）|P99（ms）|>10 ms 次数|','|---|---:|---:|---:|']
    for mode in ('default','reserve','checkpoint8'):
        x=readings(screen,mode)
        s.append(f"|{labels[mode]}|{quantile(x,.95):.3f}|{quantile(x,.99):.3f}|{sum(t>10 for t in x)}|")
    s+=['','独立验收沿用单线程、单条中文命中、公开 context() 的完整耗时。每版或配置 3 批 × 8 个独立进程 × 120 次。'
        '每个区组均包含全部对照并打乱次序，保留全部样本。每个进程核对 396 次循环回执，以及包含额外探针后的 440 张唯一回执。'
        '历史目标 P99 ≤ 1.185 ms。','',
        '|批次|版本及配置|样本数|P50（ms）|P95（ms）|P99（ms）|最大值（ms）|>10 ms 次数|','|---|---|---:|---:|---:|---:|---:|---:|']
    for batch in (1,2,3,None):
        for mode in ('previous','default','reserve'):
            x=readings(data,mode,batch)
            a1=stats(x)
            s.append(f"|{batch or '合计'}|{labels[mode]}|{len(x)}|{a1['p50']:.3f}|{a1['p95']:.3f}|{a1['p99']:.4f}|{a1['maximum']:.3f}|{sum(t>10 for t in x)}|")
    interval=block_interval(data)
    passing=sum(quantile(readings(data,'default',i),.99)<=data['reference'] for i in (1,2,3))
    s+=['',f"预留相对默认的合并 P99 差为 {cand['p99']-baseline['p99']:+.4f} ms。按批次分层、整组重采样 1,200 次，"
        f"经验 95% 区间为 [{interval[0]:+.4f}, {interval[1]:+.4f}] ms。"
        f'长停顿会在短时间内成簇，单批与总体的 P99 对其占比敏感。默认配置 {passing}/3 批达到历史目标。基于本次实验，选用已交付的 ctxreuse.3。','',
        '## 正确性与原始证据','',
        f"- 默认配置复跑 {tests['modes']['default']['hotpath_tests']+sum(tests['other_tests'].values())} 项功能回归。三种对照各自通过 7 项热路径回归，覆盖中途撤权、同连接变更、回执失败回滚和跨进程锁。"
        '独立读连接可在返回后立即验证回执，错误归属无法确认，正确归属仅能确认一次。三种配置返回文本摘要一致。','- 三种配置均为 WAL、synchronous=FULL 和 secure_delete=ON。实验只使用 D 盘临时库与临时普通文件。',
        f'- context-p99-original-22.csv 对应上次那 22 条总耗时，context-p99-reproduced-flushes.csv 是本次自然复现的 {len(long)} 条逐笔归因。',
        '- context-p99-disk-natural.json.gz、context-p99-native-files.json.gz 和 context-p99-allocation-pairs.json.gz 保存调用、存储计数或成对数据。context-p99-screen.json、context-p99-holdout.json、context-p99-tests.json 保存无插桩样本及正确性记录。','',
        '复核入口在 D 盘实验目录。','',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\probe_win_sqlite_io.py --list',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\probe_win_sqlite_io.py 16',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\capture_p99_disk.py --rounds 36 --output context-p99-disk-natural.json.gz',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\native_flush_control.py',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\compare_p99.py --screen',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\pair_p99_allocation.py',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\compare_p99.py --candidate reserve',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\check_p99_contract.py',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\report_p99_flush.py','']
    for v,digest in data['hashes'].items():
        assert hashlib.sha256((ROOT/'src'/f'moyuan_memory-{v}-py3-none-any.whl').read_bytes()).hexdigest()==digest
        s.append(f'- {v} SHA-256 为 {digest}')
    (REPORT/'context-p99-flush.md').write_text('\n'.join(s)+'\n',encoding='utf8')
    for name in ('previous','default','reserve'):
        x=readings(data,name)
        print(name,stats(x),'long',sum(t>10 for t in x))
    print('difference CI',interval,'diagnostic',b)


if __name__=='__main__':
    main()
