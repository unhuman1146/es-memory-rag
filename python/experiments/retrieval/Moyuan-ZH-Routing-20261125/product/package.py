"""Create a local optional 2.4.x candidate alongside the unchanged stable entry point."""
import base64
import csv
import io
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from shared_eval import ROOT,LOG,TMP,PREV,read,sha,write
def main():
    selection=read(LOG/'selection.json')['routes']
    adaptive=read(LOG/'adaptive-frozen.json')['policy']
    assert set(selection)=={'plain','continuity'}
    allowed={'direct','expert','neural8','neural16','context8','context16'}
    assert all(v in allowed for v in selection.values())
    stable,=(PREV/'product').glob('*.zip')
    assert sha(stable)==read(PREV/'logs/profile-plan.json')['zip']
    name='moyuan_chinese_router';version='0.1.0rc1';dist=f'{name}-{version}.dist-info'
    wheel=ROOT/'product'/f'{name}-{version}-py3-none-any.whl'
    payload={'moyuan_route3.py':(ROOT/'product/moyuan_route3.py').read_bytes(),
        'moyuan_adaptive_zh.py':(ROOT/'product/moyuan_adaptive_zh.py').read_bytes(),
        'moyuan_session_router.py':(ROOT/'product/moyuan_session_router.py').read_bytes(),
        'moyuan_adaptive_zh_policy.py':('POLICY = '+repr(adaptive)+'\n').encode(),
        'moyuan_route3_policy.py':('ROUTES = '+repr(selection)+'\n').encode(),
        dist+'/METADATA':('Metadata-Version: 2.1\nName: moyuan-chinese-router\nVersion: '+version+'\nRequires-Python: >=3.11\nRequires-Dist: moyuan-chinese-memory==0.1.1\nSummary: Optional Chinese personal timeline experiment for Moyuan 2.4.7\n\n').encode(),
        dist+'/WHEEL':b'Wheel-Version: 1.0\nGenerator: moyuan-local\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    buf=io.StringIO(newline='');wr=csv.writer(buf)
    for n,v in payload.items():wr.writerow((n,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(v).digest()).decode().rstrip('='),len(v)))
    wr.writerow((dist+'/RECORD','',''));payload[dist+'/RECORD']=buf.getvalue().encode()
    with zipfile.ZipFile(wheel,'x',zipfile.ZIP_DEFLATED) as z:
        for n,v in payload.items():z.writestr(n,v)
    kit=ROOT/'product/墨渊-2.4.7-个人记忆路由实验包.zip'
    guide='''# 墨渊 2.4.7 中文个人记忆路由实验包

解压后，在已经配好本地 Qwen3 检索依赖的 Python 3.11 环境运行：

    python -m pip install --no-index --no-deps --find-links . moyuan-memory==2.4.7 moyuan-kag-preview==0.1.0 moyuan-chinese-memory==0.1.1 moyuan-chinese-router==0.1.0rc1

模型权重和冻结专家策略沿用原安装。稳定入口仍然是 moyuan_chinese_memory.ChineseMemoryFactory。实验入口按记忆库显式配置，群聊和普通库使用原专家。示例：

    from moyuan import MemoryService
    from moyuan_session_router import from_config

    config = {"embedding_path": "本地 Qwen3-Embedding-0.6B 目录",
              "reranker_path": "本地 Qwen3-Reranker-0.6B 目录",
              "policy_path": "原 frozen-policy.json 路径", "device": "cuda"}
    factory = from_config(config, memory_profile="personal_timeline")
    service = MemoryService("独立实验库.db", adapter_factory=factory,
                            erasure_backend_id="local:zh-router-experiment")

接入端在 HumanMessage.session 传入真实会话标识时，实验入口可从该用户已处理的人类事件中传递会话标签。标签缺失、来源不完整或跨会话的记忆会跳过相邻轮次加权。正式选用前参见本轮报告中的外部盲测、时延及回答验证结果。
'''
    house=TMP/'final-wheelhouse';house.mkdir()
    with zipfile.ZipFile(stable) as src,zipfile.ZipFile(kit,'x',zipfile.ZIP_DEFLATED) as out:
        for n in src.namelist():
            if n.endswith('.whl'):
                assert '/' not in n and '\\' not in n
                v=src.read(n);out.writestr(n,v);(house/n).write_bytes(v)
        out.write(wheel,wheel.name);out.writestr('使用说明.md',guide.encode())
    (house/wheel.name).write_bytes(wheel.read_bytes())
    with zipfile.ZipFile(kit) as z:
        assert z.testzip() is None and len([n for n in z.namelist() if n.endswith('.whl')])==4
    target=TMP/'final-installed'
    subprocess.run([sys.executable,'-B','-m','pip','install','--no-index','--no-deps','--no-cache-dir','--no-compile','--target',str(target),
                    *map(str,sorted(house.glob('*.whl')))],env=dict(os.environ,PIP_DISABLE_PIP_VERSION_CHECK='1'),check=True)
    for w in house.glob('*.whl'):
        with zipfile.ZipFile(w) as z:
            for n in z.namelist():
                if not n.endswith(('/RECORD','/')):assert z.read(n)==(target/n).read_bytes()
    write(LOG/'package.json',{'wheel':sha(wheel),'kit':sha(kit),'previous':sha(stable),'offline_install':True,'all_payloads_verified':True,'selection':selection,'adaptive':adaptive})
if __name__=='__main__':main()

