"""Package the opt-in extension and validate the complete offline wheel set."""
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
from data import LOG,PRIOR,ROOT,TMP,read,save,sha

def main():
    previous,=list((PRIOR/'product').glob('*.zip'))
    assert sha(previous)==read(PRIOR/'logs/package.json')['kit']
    policy=read(LOG/'frozen.json')
    assert sha(ROOT/'product/moyuan_budget_router.py')==policy['inputs']['moyuan_budget_router.py']
    version='0.1.0rc2';dist='moyuan_budget_router-'+version+'.dist-info'
    files={'moyuan_budget_router.py':(ROOT/'product/moyuan_budget_router.py').read_bytes(),
           'moyuan_budget_memory.py':(ROOT/'product/moyuan_budget_memory.py').read_bytes(),
           'moyuan_budget_policy.py':('POLICY = '+repr(policy['policy'])+'\n').encode(),
           dist+'/METADATA':('Metadata-Version: 2.1\nName: moyuan-budget-router\nVersion: '+version+'\nRequires-Python: >=3.11\nRequires-Dist: moyuan-chinese-router==0.1.0rc1\nSummary: Chinese personal memory query budget experiment for Moyuan 2.4.7\n\n').encode(),
           dist+'/WHEEL':b'Wheel-Version: 1.0\nGenerator: moyuan-local\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    record=io.StringIO(newline='');writer=csv.writer(record)
    for n,v in files.items():
        h=base64.urlsafe_b64encode(hashlib.sha256(v).digest()).decode().rstrip('=')
        writer.writerow((n,'sha256='+h,len(v)))
    writer.writerow((dist+'/RECORD','',''));files[dist+'/RECORD']=record.getvalue().encode()
    house=TMP/'wheels';house.mkdir(exist_ok=True);name=f'moyuan_budget_router-{version}-py3-none-any.whl'
    with zipfile.ZipFile(house/name,'x',zipfile.ZIP_DEFLATED) as z:
        for n,v in files.items():z.writestr(n,v)
    guide="""# 墨渊 2.4.7 中文重排预算实验包
宿主版本 2.4.7。中文稳定插件 0.1.1。包中包含五个 wheel，需要已有的 Python 3.11+、Qwen3 检索依赖、本地模型和 2.4.x 专家策略。

解压后，在该环境下安装

    python -m pip install --no-index --no-deps --find-links . moyuan-memory==2.4.7 moyuan-kag-preview==0.1.0 moyuan-chinese-memory==0.1.1 moyuan-chinese-router==0.1.0rc1 moyuan-budget-router==0.1.0rc2

在独立个人记忆库使用实验入口

    from moyuan import MemoryService
    from moyuan_budget_memory import from_config

    config = {"embedding_path": "本地 Qwen3-Embedding-0.6B 目录",
              "reranker_path": "本地 Qwen3-Reranker-0.6B 目录",
              "policy_path": "2.4.x 的 frozen-policy.json 路径", "device": "cuda"}
    factory = from_config(config, memory_profile="personal_timeline")
    service = MemoryService("budget-test.db", adapter_factory=factory,
                            erasure_backend_id="local:zh-budget-eval")

无日期问句根据关键词和向量前五名的重合程度、首位是否相同以及分数差选择重排预算。探测对象取自两种召回的交集和分歧位置，仅允许来自当前授权范围的记录。已探测记录按融合次序放在未探测尾部之前。日期及分项问句保留既有时间线入口。普通库与群聊沿用原有配置。版本决策与完整实验数据见配套报告。
"""
    kit=ROOT/'product/墨渊-2.4.7-中文重排预算实验包.zip'
    with zipfile.ZipFile(previous) as old,zipfile.ZipFile(kit,'x',zipfile.ZIP_DEFLATED) as new:
        for n in old.namelist():
            if not n.endswith('.whl'):continue
            assert Path(n).name==n
            v=old.read(n);(house/n).write_bytes(v);new.writestr(n,v)
        new.write(house/name,name);new.writestr('使用说明.md',guide.encode())
    target=TMP/'installed'
    subprocess.run([sys.executable,'-B','-m','pip','install','--no-index','--no-deps','--no-compile','--no-cache-dir','--target',str(target),
                    *map(str,sorted(house.glob('*.whl')))],env=dict(os.environ,PIP_DISABLE_PIP_VERSION_CHECK='1'),check=True)
    with zipfile.ZipFile(kit) as z:
        wheels=[n for n in z.namelist() if n.endswith('.whl')]
        assert len(wheels)==5 and z.testzip() is None
        for name in wheels:
            with zipfile.ZipFile(io.BytesIO(z.read(name))) as w:
                for n in w.namelist():
                    if not n.endswith(('/','/RECORD')):assert w.read(n)==(target/n).read_bytes()
    save(LOG/'package.json',{'zip':sha(kit),'previous':sha(previous),'offline_install':True,'wheels':wheels,'inputs':policy['inputs']})
    print('verified wheel set',len(wheels),kit.stat().st_size,flush=True)
if __name__=='__main__':main()
