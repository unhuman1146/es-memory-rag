"""Reproduce the latency breakdown and the two-wheel comparison on the D: fixture."""
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from verify_context_reuse_wheels import ROOT, PROBE, execute

VERSIONS = ('2.4.7+ctxreuse.1', '2.4.7+ctxreuse.2')
ORDER = (0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0)
PROFILE = ROOT / 'src/profile_context_phases.py'
REPORT = ROOT / 'reports'


def stats(samples):
    return dict(n=len(samples), p50=median(samples), p95=sorted(samples)[math.ceil(.95 * len(samples))-1],
                below_one=sum(x < 1 for x in samples))


def several_hits():
    from moyuan import HumanMessage, MemoryService
    now = 1780000000
    with tempfile.TemporaryDirectory(dir=ROOT / '.agent-tmp') as tmp:
        path = Path(tmp) / 'many.db'
        svc = MemoryService(path, clock=lambda: now)
        try:
            for i in range(24):
                svc.ingest(HumanMessage(str(i), 'scope', 'author', f'周末去了泉州第{i:02d}号展厅。', now-60+i))
            svc.drain()
            samples = []
            reference = None
            for i in range(100):
                start = perf_counter_ns()
                result = svc.context('scope', 'author', '泉州', proactive=False)
                elapsed_ms = (perf_counter_ns()-start)/1e6
                if reference is None:
                    reference = result
                assert result.count > 1 and (result.text, result.count) == (reference.text, reference.count)
                if i >= 10:
                    samples.append(elapsed_ms)
            with closing(sqlite3.connect(path)) as db:
                assert db.execute('SELECT count(*) FROM my_receipts').fetchone()[0] == 100
            print(json.dumps(dict(hits=reference.count, text=hashlib.sha256(reference.text.encode()).hexdigest(),
                                  samples=samples)))
        finally:
            svc.shutdown()


def verify():
    rows, profiles, extras, tests, fixture = [], {}, [], {}, {}
    wheels = [ROOT/'src'/f'moyuan_memory-{v}-py3-none-any.whl' for v in VERSIONS]
    with tempfile.TemporaryDirectory(dir=ROOT/'.agent-tmp') as tmp:
        envs = []
        for version, wheel in zip(VERSIONS, wheels):
            target = Path(tmp)/version
            env = dict(os.environ, TMP=tmp, TEMP=tmp, TMPDIR=tmp, PYTHONPATH=str(target),
                       PIP_DISABLE_PIP_VERSION_CHECK='1', PYTHONIOENCODING='utf8')
            execute(['-m','pip','install','--no-deps','--no-index','--no-cache-dir','--no-compile',
                     '--target',str(target),str(wheel)],env,isolated=False)
            install = json.loads(execute(['-c','import json, moyuan, importlib.metadata as m; '
                'print(json.dumps([moyuan.__version__,m.version("moyuan-memory"),moyuan.__file__]))'],env))
            assert install[:2] == [version, version] and Path(install[2]).is_relative_to(target)
            demo = json.loads(execute(['-m','moyuan','demo'],env))
            assert demo['status']['version'] == version and demo['owner_context'] != demo['other_context']
            envs.append(env)
            profiles[version] = []
        legacy = str(Path(__file__).with_name('check_legacy_erasure_fixture.py'))
        for version, env in zip(VERSIONS, envs):
            fixture[version] = json.loads(execute([legacy,'--replay'],env))
        assert fixture[VERSIONS[0]] == fixture[VERSIONS[1]]
        suites = {'2.4.7': [legacy],
                  'connection': [str(ROOT/'src/test_context_connection_reuse.py')],
                  'hotpath': [str(ROOT/'src/test_context_hotpath.py')]}
        for name, suite in suites.items():
            tests[name] = execute(suite, envs[1]).strip()
            assert tests[name].endswith('OK')
        for seq in ORDER:
            sample_path = Path(tmp)/'sample.json'
            out = execute([str(PROBE),'--normal-samples',str(sample_path)], envs[seq])
            assert 'verified receipt delta 396' in out and 'connects 0 CREATE TABLE IF NOT EXISTS 0 CREATE INDEX IF NOT EXISTS 0 table_info 0' in out
            samples = json.loads(sample_path.read_text())
            assert len(samples) == 120
            rows.append(dict(version=VERSIONS[seq], samples=samples))
            print(VERSIONS[seq], stats(samples), flush=True)
        for seq in (0, 1, 1, 0, 0, 1):
            target = Path(tmp)/'phases.json'
            execute([str(PROFILE),'--json',str(target)],envs[seq])
            profiles[VERSIONS[seq]].append(json.loads(target.read_text()))
            multi = json.loads(execute([str(Path(__file__).resolve()),'--several-hits'], envs[seq]))
            extras.append(dict(version=VERSIONS[seq], **multi))
    before, after = (profiles[v][0] for v in VERSIONS)
    assert (before['text_sha256'], before['hits'], before['calls']) == (after['text_sha256'], after['hits'], after['calls'])
    assert len({(p['text_sha256'],p['hits']) for group in profiles.values() for p in group}) == 1
    for group in profiles.values():
        for p in group:
            assert p['calls'] == before['calls'] and all(p['sql'][s] == 1 for s in ('INSERT','DELETE','COMMIT'))
    assert len({(e['text'], e['hits']) for e in extras}) == 1
    data = dict(python=sys.version.split()[0], sqlite=sqlite3.sqlite_version,
                wheels={w.name: hashlib.sha256(w.read_bytes()).hexdigest() for w in wheels},
                tests=tests, legacy_fixture=fixture, runs=rows, profiles=profiles, multiple_hits=extras)
    (REPORT/'context-hotpath-data.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
    write_report(data)


def write_report(data):
    a,b = VERSIONS
    runs, profiles, extras = data['runs'], data['profiles'], data['multiple_hits']
    before, after = profiles[a][0], profiles[b][0]
    lines = ['# 墨渊 Python context() 热调用耗时','',
        f"Windows / D 盘，Python {data['python']}，SQLite {data['sqlite']}。两个本地 wheel 独立离线安装。"
        '计时从调用公开 context() 开始，直到返回。每次均持跨进程锁、执行权限检查并同步提交唯一回执。','',
        '## 同一探针的无插桩复测','',
        '同一用户、同一查询、一条命中、单线程。沿用连接复用测试的查询、预热、磁盘库和轮换对照。'
        '每版 6 个独立进程，每进程取正常路径的 120 次热调用，合并原始样本取中位数和最近秩 P95。每轮另核对含预热和生命周期对照在内的 396 张回执、记忆修订和表结构。', '',
        '|版本|调用数|P50（ms）|P95（ms）|低于 1 ms|','|---|---:|---:|---:|---:|']
    def add_summary(v, group):
        s = stats([x for r in group if r['version']==v for x in r['samples']])
        lines.append(f"|{v}|{s['n']}|{s['p50']:.3f}|{s['p95']:.3f}|{s['below_one']}/{s['n']}|")
    for v in VERSIONS:
        add_summary(v,runs)
    lines += ['','|轮次|版本|P50（ms）|P95（ms）|','|---:|---|---:|---:|']
    for i, r in enumerate(runs, 1):
        s = stats(r['samples'])
        lines.append(f"|{i}|{r['version']}|{s['p50']:.3f}|{s['p95']:.3f}|")
    lines += ['','## 分段互斥计时','',
        '另起进程，每版 3 轮 × 120 次。表中是每段的算术平均毫秒数，扣除嵌套子段，百分比按插桩版总耗时计算。'
        '计时包装本身有成本，端到端结论取上一表。','',
        '|阶段|复用连接版（ms）|基线占比|本次优化（ms）|','|---|---:|---:|---:|']
    def phase(v,key):
        return mean(p['phases'].get(key,{}).get('mean',0) for p in profiles[v])
    for key,label in [('render date','日期渲染（含解析时区）'),('retrieval/render','其余检索和渲染'),
            ('authority checks','权限与候选记录校验'),('file lock enter/exit','获取和释放跨进程锁'),
            ('erasure/state','删除任务与用户状态读取'),('reserve writer','显式预留本地写事务'),
            ('receipt statements','回执写入与过期清理（SQL 执行）'),('transaction commit/exit','回执事务同步提交'),
            ('other','其他服务逻辑与计时开销'),('total','总计')]:
        lines.append(f'|{label}|{phase(a,key):.3f}|{phase(a,key)/phase(a,"total"):.1%}|{phase(b,key):.3f}|')
    lines += ['', f"同一命中在两版中都调用授权行检查 {after['calls']['authorized_row']} 次、注入策略检查 "
        f"{after['calls']['MemoryEngine.injection_allowed']} 次，以及完成后的批次检查 "
        f"{after['calls']['ChatPath._authority_batch']} 次。主库 SELECT 由 {before['sql']['SELECT']} 降至 "
        f"{after['sql']['SELECT']}，其中按记忆 ID 的查询由 {before['reads_by_id']} 降至 {after['reads_by_id']}。"
        '两版各执行一次回执 INSERT、一次过期清理和一次 COMMIT，返回文本的 SHA-256 相同。','',
        '单独用常驻的原生 SQLite 连接在同一批测试库上写入回执、清理并提交，用于估计当前磁盘的写入成本。'
        '沿用 WAL、synchronous=FULL、secure_delete=ON、真实回执内容和每次新生成的 UUID。'
        '两版合计六轮，每轮 120 次，各轮 P50 的中位数为 '
        f"{median(p['durable_write_only_ms']['p50'] for group in profiles.values() for p in group):.3f} ms，"
        f"P95 的中位数为 {median(p['durable_write_only_ms']['p95'] for group in profiles.values() for p in group):.3f} ms。",'',
        '## 多条命中的补测','',
        f"同一用户 24 条不同记录，查询命中并返回 {extras[0]['hits']} 条。每版 3 轮，每轮预热 10 次再计 90 次。"
        '每轮核对 100 张回执，跨版核对返回文本摘要和条数。','',
        '|版本|调用数|P50（ms）|P95（ms）|低于 1 ms|','|---|---:|---:|---:|---:|']
    for v in VERSIONS:
        add_summary(v,extras)
    counts = [int(re.search(r'Ran (\d+) tests?',s).group(1)) for s in data['tests'].values()]
    lines += ['', '## 代码与验证','',
        '- 缓存按配置名解析的时区。此环境缺少 IANA 时区数据，原版每次渲染日期都会重新查找数据包后使用上海时区的既有回退值。',
        '- 仅内置词面适配器在一次 SQLite 写事务中复用当次取得的权威行，各道权限判断仍照常执行。事务预先取得写权限，其他连接的写入可能在本地检索期间等待。若本连接在读取期间发生写入，后续校验立即恢复逐次读库。外接检索和重排回调执行期间仍可观察独立写入。',
        '- Windows 热路径复用锁文件句柄，每次调用仍获取并释放同一字节范围的锁。并发借用失败时使用独立句柄，shutdown() 释放常驻句柄。POSIX 沿用逐次打开锁文件的方式。',
        f'- 本地安装包通过 {sum(counts)} 项回归（原版边界与删除 {counts[0]}、连接生命周期 {counts[1]}、本次权限/事务/锁/日期 {counts[2]}）。两版 CLI demo 均通过。测试包含外部撤权、渲染中修订变化、敏感记忆、跨用户、回执已提交且只能确认一次、过期清理及出错回滚、旧进程锁互斥。',
        '- 旧删除测试曾在真实挂钟下报 2 次删除。以相同种子在两版均复现，额外一次来自另一条 1970 年的记录触发日常随机遗忘。正式功能回归给该旧测试套件注入与事件一致的模拟时间（201 秒），仍运行原文件全部断言。性能探针有自己的固定时钟。',
        '- 正式计时限于 Windows 暖库、单线程及本地词面检索。独立安装保留 2.4.7 发布版渲染；D 盘实验环境另保留既有 2.4.8-dev 渲染改动。','',
        '完整样本、分段统计和测试日志见同目录 context-hotpath-data.json。复测命令可在 D 盘实验目录运行。','',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\verify_context_hotpath.py','']
    lines.extend(f'- {name} SHA-256 为 {digest}' for name,digest in data['wheels'].items())
    (REPORT/'context-hotpath.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__ == '__main__':
    if sys.argv[1:] == ['--several-hits']:
        several_hits()
    elif sys.argv[1:] == ['--report-only']:
        write_report(json.loads((REPORT/'context-hotpath-data.json').read_text(encoding='utf8')))
    else:
        verify()
