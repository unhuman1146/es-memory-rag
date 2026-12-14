"""Build version 0.1.1, install the bundle and freeze fresh group regression cases."""
import base64
import csv
import hashlib
import io
import os
import subprocess
import sys
import zipfile
from bench_zh import BASE, LOG, PREVIOUS, ROOT, TMP, read, sha, write
from group_regression import SPLIT

VERSION='0.1.1'
KIT=ROOT/'product/墨渊-2.4.7-中文检索包.zip'
def main():
    import collections
    assert read(LOG/'selected.json')['preset']=='hybrid'
    host,=(BASE.parents[1]/'evidence/dist').glob('moyuan_memory-2.4.7-*.whl')
    graph,=PREVIOUS.glob('*.whl')
    assert sha(host)==read(PREVIOUS.parent/'logs/freeze.json')['wheel'] and sha(graph)==read(LOG/'install.json')['dependency']
    wheel=ROOT/'product'/('moyuan_chinese_memory-'+VERSION+'-py3-none-any.whl')
    dist='moyuan_chinese_memory-'+VERSION+'.dist-info'
    payload={n:(ROOT/'product'/n).read_bytes() for n in ('moyuan_chinese.py','moyuan_chinese_memory.py')}
    payload[dist+'/METADATA']=('Metadata-Version: 2.1\nName: moyuan-chinese-memory\nVersion: '+VERSION+'\nRequires-Python: >=3.11\nRequires-Dist: moyuan-memory==2.4.7\nRequires-Dist: moyuan-kag-preview==0.1.0\nSummary: Profile-specific Chinese memory retrieval\n\n').encode()
    payload[dist+'/WHEEL']=b'Wheel-Version: 1.0\nGenerator: moyuan-local\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
    s=io.StringIO(newline='');w=csv.writer(s)
    for n,v in payload.items():w.writerow([n,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(v).digest()).decode().rstrip('='),len(v)])
    w.writerow([dist+'/RECORD','','']);payload[dist+'/RECORD']=s.getvalue().encode()
    if not wheel.exists():
        with zipfile.ZipFile(wheel,'x',zipfile.ZIP_DEFLATED) as z:
            for n,v in payload.items():z.writestr(n,v)
    with zipfile.ZipFile(wheel) as z:
        assert set(z.namelist())==set(payload) and all(z.read(n)==v for n,v in payload.items())
    guide=('# 墨渊 2.4.7 中文检索包\n\n内含宿主和两个扩展。运行环境、Qwen3-Embedding-0.6B、Qwen3-Reranker-0.6B 与墨渊原冻结专家策略沿用本地安装。\n\n'
           '解压到同一目录后，在已有检索依赖的 Python 3.11 环境执行\n\n'
           '    python -m pip install --no-index --no-deps --find-links . moyuan-memory==2.4.7 moyuan-kag-preview==0.1.0 moyuan-chinese-memory==0.1.1\n\n'
           '普通中文和群聊使用原专家排序；带日期的个人日志、日程和生活记录可单独启用时间检索。每个记忆库配置一次。不同用户继续通过宿主授权隔离。\n\n'
           '    from moyuan import MemoryService\n'
           '    from moyuan_chinese_memory import ChineseMemoryFactory\n\n'
           '    config = {"embedding_path": "你的嵌入模型目录", "reranker_path": "你的重排模型目录",\n'
           '              "policy_path": "你的 frozen-policy.json", "device": "cuda"}\n'
           '    default = ChineseMemoryFactory.from_config(config)\n'
           '    group = ChineseMemoryFactory.from_config(config, memory_profile="group_chat")\n'
           '    journal = ChineseMemoryFactory.from_config(config, memory_profile="personal_timeline")\n'
           '    service = MemoryService("个人日志实验.db", adapter_factory=journal,\n'
           '                            erasure_backend_id="local:chinese-journal")\n\n'
           '个人时间线配置在中文 LifeBench 留出题上优于固定 16 条重排，直接套用到真实群聊会降低召回。默认配置沿用宿主对普通问题的检索和显式两跳 KAG 证据能力。详细结果见随交付的中文实验报告。\n')
    if not KIT.exists():
        with zipfile.ZipFile(KIT,'x',zipfile.ZIP_DEFLATED) as z:
            for w in (host,graph,wheel):z.write(w,w.name)
            z.writestr('使用说明.md',guide.encode())
    payload_dir=TMP/'profiles-wheelhouse';payload_dir.mkdir(exist_ok=True)
    target=TMP/'profiles-installed'
    with zipfile.ZipFile(KIT) as z:
        assert z.testzip() is None and z.read('使用说明.md')==guide.encode()
        for w in (host,graph,wheel):
            p=payload_dir/w.name;p.write_bytes(z.read(w.name));assert sha(p)==sha(w)
    if not target.exists():
        subprocess.run([sys.executable,'-B','-m','pip','install','--no-index','--no-deps','--no-compile','--no-cache-dir','--find-links',str(payload_dir),'--target',str(target),
                        'moyuan-memory==2.4.7','moyuan-kag-preview==0.1.0','moyuan-chinese-memory=='+VERSION],
                       env=dict(os.environ,PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONDONTWRITEBYTECODE='1'),check=True)
    for artifact in (host,graph,wheel):
        with zipfile.ZipFile(artifact) as z:
            for n in z.namelist():
                if not n.endswith(('/RECORD','/')):assert z.read(n)==(target/n).read_bytes()
    used={i for ids in read(LOG/'group-plan.json')['sample'].values() for i in ids}
    groups=collections.defaultdict(list)
    for q in read(SPLIT/'test.queries.json'):
        if q['id'] not in used:groups[q['group']].append(q['id'])
    ordered={g:sorted(qs,key=lambda q:hashlib.sha256(('zh-profile-regression-247:'+q).encode()).digest()) for g,qs in sorted(groups.items())}
    # One historical group has no unused questions. Round-robin the remaining groups by ID.
    selected={g:[] for g in ordered}
    for g,q in [(g,ids[i]) for i in range(max(map(len,ordered.values()))) for g,ids in ordered.items() if i<len(ids)][:24]:
        selected[g].append(q)
    assert sum(map(len,selected.values()))==24 and not used.intersection(q for ids in selected.values() for q in ids)
    write(LOG/'profile-plan.json',{'sample':selected,'excluded':len(used),'source':sha(ROOT/'product/profile_verify.py'),
                                   'wheel':sha(wheel),'zip':sha(KIT),'entry':sha(ROOT/'product/moyuan_chinese_memory.py'),
                                   'host':sha(host),'kag':sha(graph),'version':VERSION,'offline_installed':True})
if __name__=='__main__':main()

