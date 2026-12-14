"""Offline install, verify, and time the two wheels in separate Python processes."""
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT/'.agent-tmp/context_sqlite_probe.py'
STOCK_TESTS = Path.home()/'Desktop/四方案实测版/申报书生成脚本/evidence/02-tests'
VERSIONS = ('2.4.7','2.4.7+ctxreuse.1')


def execute(args, env, *, isolated=True):
    flags = ['-B','-X','utf8'] + (['-S'] if isolated else [])
    result = subprocess.run([sys.executable,*flags,*args],env=env,stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,encoding='utf8',cwd=ROOT,timeout=120)
    if result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout


def main():
    rows = []
    with tempfile.TemporaryDirectory(dir=ROOT/'.agent-tmp') as tmp:
        envs = []
        for version in VERSIONS:
            target = Path(tmp)/version
            wheel = ROOT/'src'/f'moyuan_memory-{version}-py3-none-any.whl'
            env = dict(os.environ,TMP=tmp,TEMP=tmp,TMPDIR=tmp,PYTHONPATH=str(target),
                       PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONIOENCODING='utf8')
            execute(['-m','pip','install','--no-cache-dir','--no-deps','--no-index','--no-compile',
                     '--target',str(target),str(wheel)],env,isolated=False)
            version_info = json.loads(execute(['-c','import importlib.metadata as m, json, moyuan; '
                'print(json.dumps([m.version("moyuan-memory"),moyuan.__version__,moyuan.__file__]))'],env))
            assert version_info[:2] == [version,version] and Path(version_info[2]).is_relative_to(target)
            demo = json.loads(execute(['-m','moyuan','demo'],env))
            assert demo['status']['version'] == version and demo['owner_context'] != demo['other_context']
            envs.append(env)
        for script in (['-m','unittest','discover','-s',str(STOCK_TESTS),'-p','test_v247_fixes.py'],
                       [str(ROOT/'src/test_context_connection_reuse.py')]):
            print(execute(script,envs[1]).strip())
        for seq in (0,1,1,0,0,1):
            output = execute([str(PROBE)],envs[seq])
            matched = re.search(r'^normal n=120 median=([\d.]+) ms p95=([\d.]+) ms$',output,re.M)
            trace = re.search(r'connects (\d+) CREATE TABLE IF NOT EXISTS (\d+) CREATE INDEX IF NOT EXISTS (\d+) table_info (\d+)',output)
            assert trace and matched and 'verified receipt delta 396' in output
            assert tuple(map(int,trace.groups())) == ((1,7,2,2) if seq==0 else (0,0,0,0))
            rows.append((VERSIONS[seq],*map(float,matched.groups())))
            print(VERSIONS[seq],matched[0])
    report = ['# Python context() 主库连接复用验证','',
        f'Windows，Python {sys.version.split()[0]}，SQLite {sqlite3.sqlite_version}。两版 wheel 分别离线安装，按原、修、修、原、原、修的顺序在独立进程中运行同一探针。每版 3 轮，每轮 120 次热调用。每轮表格项为该轮中位数与 P95，单位毫秒。','',
        '|运行顺序|安装版本|中位数|P95|','|---:|---|---:|---:|']
    report.extend(f'|{n}|{v}|{p50:.3f}|{p95:.3f}|' for n,(v,p50,p95) in enumerate(rows,1))
    report += ['', '## 汇总','']
    for v in VERSIONS:
        data = [r for r in rows if r[0]==v]
        a,b = (median(r[j] for r in data) for j in (1,2))
        print(v,'median of run P50/P95',a,b)
        report.append(f'- {v} 的三轮 P50、P95 各取中位数，分别为 {a:.3f}、{b:.3f} 毫秒。')
    report += ['', '## 口径和复核','',
        '一个服务实例、一个有持久记录的磁盘库、单线程、同一用户和查询、本地词面检索。计时覆盖锁、权限和状态读取、检索、上下文渲染、回执写入及提交。建库、预热、大模型和外接向量索引均不在计时内。每轮验证召回文本和条数不变、396 次含对照与预热的调用均有回执、主库模式版本和记忆 ID/修订号不变。原版热查询打开一次连接，执行七条建表和两条建索引检查；修订版三项均为零。','',
        '修订版通过六个连接生命周期回归和六个随 2.4.7 提供的边界/删除回归，两份安装包均通过 CLI demo。此次验证为 Windows，进程隔离用 spawn 测试。','',
        '源码补丁为 src/patch-context-sqlite-reuse.diff。可安装 wheel 保留 2.4.7 发布版渲染逻辑；原实验环境保留既有渲染补丁。服务结束时调用 shutdown() 以释放主库句柄。','',
        '复测命令（在 D:\\moyuan-eval 运行）','',
        '    .\\venv\\Scripts\\python.exe -B -X utf8 .agent-tmp\\verify_context_reuse_wheels.py','']
    for v in VERSIONS:
        pkg = ROOT/'src'/f'moyuan_memory-{v}-py3-none-any.whl'
        report.append(f'- {pkg.name} SHA-256：{hashlib.sha256(pkg.read_bytes()).hexdigest()}')
    (ROOT/'reports/context-sqlite-reuse.md').write_text('\n'.join(report)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
