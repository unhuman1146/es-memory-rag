"""Build the optional eleven-wheel offline kit and verify it in a clean install target."""
import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import zipfile
from env8 import ROOT,TMP,LOG,RC7,read,save,sha

def main():
    frozen=read(LOG/'selected.json')
    src=ROOT/'product/moyuan_conditional_memory.py'
    assert sha(src)==frozen['module']
    old,=(RC7/'product').glob('*.zip');assert sha(old)==read(RC7/'logs/package.json')['zip']
    house=TMP/'final-wheelhouse';house.mkdir();target=TMP/'final-installed'
    project='moyuan_conditional_memory';version='0.1.0rc8';dist=f'{project}-{version}.dist-info'
    wheel=house/f'{project}-{version}-py3-none-any.whl'
    entries={src.name:src.read_bytes(),'moyuan_conditional_policy.py':('POLICY = '+repr(frozen['policy'])+'\n').encode(),
        dist+'/METADATA':f'Metadata-Version: 2.1\nName: moyuan-conditional-memory\nVersion: {version}\nRequires-Python: >=3.11\nRequires-Dist: moyuan-order-memory==0.1.0rc7\nSummary: Optional Qwen evidence reranker for Moyuan 2.4.7\n\n'.encode(),
        dist+'/WHEEL':b'Wheel-Version: 1.0\nGenerator: moyuan-local\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    buf=io.StringIO(newline='');writer=csv.writer(buf)
    for name,v in entries.items():
        writer.writerow((name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(v).digest()).decode().rstrip('='),len(v)))
    writer.writerow((dist+'/RECORD','',''));entries[dist+'/RECORD']=buf.getvalue().encode()
    with zipfile.ZipFile(wheel,'x',zipfile.ZIP_DEFLATED) as z:
        for n,v in entries.items():z.writestr(n,v)
    guide="""# 墨渊 2.4.7 中文按需补读 RC8 实验扩展

需要 Python 3.11+、现有本地 Qwen3 检索依赖、两个 Qwen3-0.6B 模型目录和墨渊专家策略文件。解压后进入该目录，在 PowerShell 中安装十一个 wheel。

    $wheels = (Get-ChildItem -Filter *.whl).FullName
    python -m pip install --no-index --no-deps $wheels

在个人时间线显式启用实验扩展。

    from moyuan import MemoryService
    from moyuan_conditional_memory import from_config

    config = {"embedding_path": "本地 Qwen3-Embedding-0.6B 目录",
              "reranker_path": "本地 Qwen3-Reranker-0.6B 目录",
              "policy_path": "D:/moyuan-next-20261116/runs/v242/evaluation/frozen-policy.json",
              "device": "cuda"}
    factory = from_config(config, memory_profile="personal_timeline")
    service = MemoryService("order-test.db", adapter_factory=factory,
                            erasure_backend_id="local:zh-order-rc8")

宿主 2.4.7，中文稳定扩展 0.1.1。RC8 只改变显式启用的个人时间线。日期开头的日记在 token 预算内评分，分别融合候选分数以确定前十名单和前十内部顺序。多人对话根据首遍分差和召回一致性决定是否补读，只对选中的少数候选重新评分。角色式长会话对第十名附近的候选比较另一种文档视图。每条候选继续使用原始授权边界、记忆 ID、来源和回执。实验报告、逐题复盘与封存日志在成品目录中。
"""
    kit=ROOT/'product/墨渊-2.4.7-中文按需补读RC8实验包.zip'
    with zipfile.ZipFile(old) as prev,zipfile.ZipFile(kit,'x',zipfile.ZIP_DEFLATED) as z:
        for n in prev.namelist():
            if n.endswith('.whl'):
                assert Path(n).name==n
                v=prev.read(n);(house/n).write_bytes(v);z.writestr(n,v)
        z.write(wheel,wheel.name);z.writestr('使用说明.md',guide.encode())
    subprocess.run([sys.executable,'-B','-m','pip','install','--no-cache-dir','--no-compile','--no-index','--no-deps','--target',str(target),*map(str,sorted(house.glob('*.whl')))],
                   env=dict(os.environ,PIP_DISABLE_PIP_VERSION_CHECK='1'),check=True)
    with zipfile.ZipFile(kit) as z:
        wheels=[n for n in z.namelist() if n.endswith('.whl')];assert len(wheels)==11 and z.testzip() is None
        for n in wheels:
            with zipfile.ZipFile(io.BytesIO(z.read(n))) as w:
                for f in w.namelist():
                    if not f.endswith(('/RECORD','/')):assert (target/f).read_bytes()==w.read(f)
    save(LOG/'package.json',{'zip':sha(kit),'wheel':sha(wheel),'base_kit':sha(old),'wheels':wheels,'offline_install':True,'all_installed_bytes_checked':True})
    print('verified kit',kit.stat().st_size)
if __name__=='__main__':main()
