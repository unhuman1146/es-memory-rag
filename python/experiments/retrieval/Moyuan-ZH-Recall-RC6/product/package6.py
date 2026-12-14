"""Make an opt-in nine-wheel offline kit and verify it from a clean install target."""
import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import zipfile
from env6 import ROOT,TMP,LOG,RC5,read,save,sha

def main():
    frozen=read(LOG/'locked.json');protocol=read(LOG/'ready.json')
    src=ROOT/'product/moyuan_record_memory.py'
    assert sha(src)==protocol['code'][src.name] and sha(LOG/'locked.json')==protocol['freeze']
    old,=(RC5/'product').glob('*.zip');assert sha(old)==read(RC5/'logs/package.json')['zip']
    house=TMP/'wheelhouse';house.mkdir();target=TMP/'installed'
    project='moyuan_record_memory';version='0.1.0rc6';dist=f'{project}-{version}.dist-info'
    wheel=house/f'{project}-{version}-py3-none-any.whl'
    entries={src.name:src.read_bytes(),'moyuan_record_policy.py':('POLICY = '+repr(frozen['policy'])+'\n').encode(),
        dist+'/METADATA':f'Metadata-Version: 2.1\nName: moyuan-record-memory\nVersion: {version}\nRequires-Python: >=3.11\nRequires-Dist: moyuan-attributed-memory==0.1.0rc5\nSummary: Optional Qwen evidence reranker for Moyuan 2.4.7\n\n'.encode(),
        dist+'/WHEEL':b'Wheel-Version: 1.0\nGenerator: moyuan-local\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    buf=io.StringIO(newline='');writer=csv.writer(buf)
    for name,v in entries.items():
        writer.writerow((name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(v).digest()).decode().rstrip('='),len(v)))
    writer.writerow((dist+'/RECORD','',''));entries[dist+'/RECORD']=buf.getvalue().encode()
    with zipfile.ZipFile(wheel,'x',zipfile.ZIP_DEFLATED) as z:
        for n,v in entries.items():z.writestr(n,v)
    guide="""# 墨渊 2.4.7 中文记录召回实验包

在已有本地 Qwen3 检索依赖的 Python 3.11+ 环境中解压，运行以下命令安装包内九个 wheel。

    python -m pip install --no-index --no-deps --find-links . moyuan-memory==2.4.7 moyuan-kag-preview==0.1.0 moyuan-chinese-memory==0.1.1 moyuan-chinese-router==0.1.0rc1 moyuan-budget-router==0.1.0rc2 moyuan-token-memory==0.1.0rc3 moyuan-evidence-memory==0.1.0rc4 moyuan-attributed-memory==0.1.0rc5 moyuan-record-memory==0.1.0rc6

在独立的个人记忆库显式接入实验路由。

    from moyuan import MemoryService
    from moyuan_record_memory import from_config

    config = {"embedding_path": "本地 Qwen3-Embedding-0.6B 目录",
              "reranker_path": "本地 Qwen3-Reranker-0.6B 目录",
              "policy_path": "原 frozen-policy.json 路径", "device": "cuda"}
    factory = from_config(config, memory_profile="personal_timeline")
    service = MemoryService("record-test.db", adapter_factory=factory,
                            erasure_backend_id="local:zh-record-rc6")

中文稳定扩展为 0.1.1。实验路由复用上一候选的向量和关键词召回池，从当前获准检索的候选原文挑选片段，用同一 Qwen3 重排器打分。提问明确点名对话参与者时，对其发言单独取段打分。角色式长对话沿用 RC4 的片段和权重，已建索引可复用文档 token。日期开头的个人记录在总 token 预算内选择片段。多条不同长度的记录共享问题前缀，并用隔离的注意力掩码在同一批中打分。日期和分项题走既有时间线路线，普通和群聊库沿用原入口。成品复用已有模型权重和专家策略。盲测结果见配套实验报告。
"""
    guide += """
个人日志的第一行可为 YYYY-MM-DD，下一行起放记录正文。宿主保存为单条“原话”事实时，扩展读取其中的日志正文评分，并继续通过宿主的原始记忆 ID、版本和回执引用证据。通过 factory.last_backend.index.last_trace 可核对该分支的 kind 为 dated_records 及实际前向 token 数。
"""
    kit=ROOT/'product/墨渊-2.4.7-中文记录召回实验包.zip'
    with zipfile.ZipFile(old) as prev,zipfile.ZipFile(kit,'x',zipfile.ZIP_DEFLATED) as z:
        for n in prev.namelist():
            if n.endswith('.whl'):
                assert Path(n).name==n
                v=prev.read(n);(house/n).write_bytes(v);z.writestr(n,v)
        z.write(wheel,wheel.name);z.writestr('使用说明.md',guide.encode())
    subprocess.run([sys.executable,'-B','-m','pip','install','--no-cache-dir','--no-compile','--no-index','--no-deps','--target',str(target),*map(str,sorted(house.glob('*.whl')))],
                   env=dict(os.environ,PIP_DISABLE_PIP_VERSION_CHECK='1'),check=True)
    with zipfile.ZipFile(kit) as z:
        wheels=[n for n in z.namelist() if n.endswith('.whl')];assert len(wheels)==9 and z.testzip() is None
        for n in wheels:
            with zipfile.ZipFile(io.BytesIO(z.read(n))) as w:
                for f in w.namelist():
                    if not f.endswith(('/RECORD','/')):assert (target/f).read_bytes()==w.read(f)
    save(LOG/'package.json',{'zip':sha(kit),'wheel':sha(wheel),'base_kit':sha(old),'wheels':wheels,'offline_install':True,'all_installed_bytes_checked':True})
    print('verified kit',kit.stat().st_size)
if __name__=='__main__':main()
