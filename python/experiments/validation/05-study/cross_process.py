"""Run with the installed 2.4.7 wheel, using only synthetic identities."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from moyuan import MemoryService, HumanMessage

P = argparse.ArgumentParser()
P.add_argument('--phase', choices=['write', 'read'])
P.add_argument('--db', type=Path)
P.add_argument('--output', type=Path)
args = P.parse_args()

def worker(phase, db):
    mem = MemoryService(db)
    data = {'pid':os.getpid(), 'version':mem.status()['version']}
    assert data['version'] == '2.4.7'
    if phase == 'write':
        data['inputs'] = []
        for idx, sentence in enumerate(['我住在北京', '我现在住在上海']):
            event = HumanMessage('case-' + str(idx), 'class', 'A', sentence,
                                 1794355200 + idx * 604800, session=f'week-{idx+1}')
            receipt = mem.ingest(event)
            assert receipt['status'] == 'queued' and mem.drain() == 1
            data['inputs'].append({'text':sentence, 'key':receipt['key']})
    else:
        data['contexts'] = {author:mem.context('class',author,'常住').text for author in ['A','B']}
    return data

if args.phase:
    print(json.dumps(worker(args.phase, args.db), ensure_ascii=True))
else:
    with tempfile.TemporaryDirectory() as directory:
        def run(phase):
            command = [sys.executable, __file__, '--phase', phase, '--db', str(Path(directory)/'case.db')]
            return json.loads(subprocess.check_output(command))
        write = run('write')
        read = run('read')
    mine,other = read['contexts']['A'],read['contexts']['B']
    source = write['inputs'][1]['key']
    assert '上海' in mine and '北京' not in mine
    assert '北京' not in other and '上海' not in other
    assert source in mine
    result = {'write':write, 'read':read, 'query':'常住', 'assertions_passed':True}
    if args.output:
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"墨渊 2.4.7  |  跨进程记忆验证\n")
    print(f"写入进程 PID {write['pid']}")
    for i, item in enumerate(write['inputs'], 1):
        print(f"  会话 {i}  甲：{item['text']}")
    print(f"  写入已完成，进程已退出。\n")
    print(f"读取进程 PID {read['pid']}  |  同一数据库  |  查询：常住")
    print("  甲 " + next(row.split('｜')[-1].split('（')[0] for row in mine.splitlines() if '上海' in row))
    print("  乙 " + next(row for row in other.splitlines() if '未加载事实' in row))
    print("\n来源核对")
    print("  " + source)
    print("  甲的返回标识与第二次输入的标识一致。")
    print("\n通过   甲取到新住址，旧住址未返回；乙未取到甲的住址。")
