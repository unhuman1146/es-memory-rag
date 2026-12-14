"""Install both optional wheels to scratch and test the real service through the installed files."""
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile
from bench_zh import BASE, HOME, LOG, POLICY, PREVIOUS, ROOT, TMP, read, sha, write

def build():
    out=ROOT/'product'/'moyuan_chinese_memory-0.1.0-py3-none-any.whl'
    dist='moyuan_chinese_memory-0.1.0.dist-info'
    preset=read(LOG/'selected.json')['preset']
    if preset not in {'hybrid','light','balanced','deep'}:raise ValueError('unknown selected preset')
    entry=('"""Chinese retrieval configured with the independently selected development preset."""\n'
           'from moyuan_chinese import ChineseMemoryFactory as _ChineseFactory\n\n'
           'class ChineseMemoryFactory(_ChineseFactory):\n'
           f'    chinese_preset = {preset!r}\n')
    payload={'moyuan_chinese.py':(ROOT/'product/moyuan_chinese.py').read_bytes(),'moyuan_chinese_memory.py':entry.encode(),
             dist+'/METADATA':b'Metadata-Version: 2.1\nName: moyuan-chinese-memory\nVersion: 0.1.0\nRequires-Python: >=3.11\nRequires-Dist: moyuan-memory==2.4.7\nRequires-Dist: moyuan-kag-preview==0.1.0\nSummary: Optional Chinese time-aware query routing for Moyuan\n\n',
             dist+'/WHEEL':b'Wheel-Version: 1.0\nGenerator: moyuan-local\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    s=io.StringIO(newline='');w=csv.writer(s)
    for k,v in payload.items():w.writerow([k,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(v).digest()).decode().rstrip('='),len(v)])
    w.writerow([dist+'/RECORD','','']);payload[dist+'/RECORD']=s.getvalue().encode()
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
        for k,v in payload.items():z.writestr(k,v)
    return out
def main():
    import importlib
    baseline,=PREVIOUS.glob('*.whl')
    wheel=build();target=TMP/'installed'
    subprocess.run([sys.executable,'-B','-m','pip','install','--no-index','--no-deps','--no-compile','--no-cache-dir','--target',str(target),str(baseline),str(wheel)],check=True,
                   env=dict(os.environ,PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONDONTWRITEBYTECODE='1'))
    for name in ('moyuan_chinese','moyuan_kag_preview','moyuan_kag_learned'):sys.modules.pop(name,None)
    sys.path.insert(0,str(target));plugin=importlib.import_module('moyuan_chinese_memory')
    assert Path(plugin.__file__).resolve().parent==target.resolve()
    assert Path(sys.modules['moyuan_chinese'].__file__).resolve().parent==target.resolve()
    with zipfile.ZipFile(wheel) as z:
        assert z.testzip() is None
        for n in z.namelist():
            if not n.endswith('/RECORD'):assert z.read(n)==(target/n).read_bytes()
    from moyuan import HumanMessage,MemoryService
    factory=plugin.ChineseMemoryFactory.from_config({'embedding_path':str(HOME/'models/Qwen3-Embedding-0.6B'),
        'reranker_path':str(HOME/'models/Qwen3-Reranker-0.6B'),'device':'cuda','policy_path':str(POLICY)})
    assert factory.chinese_preset==read(LOG/'selected.json')['preset']
    with tempfile.TemporaryDirectory(dir=TMP) as f:
        service=MemoryService(Path(f)/'smoke.db',adapter_factory=factory,erasure_backend_id='local:chinese')
        def remember(id,owner,msg):
            event=HumanMessage(id,'demo',owner,'记住：'+msg,time.time());service.ingest(event);service.drain()
            return event.key
        a=remember('1','A','2026年5月6日在松桥书店买了蓝色笔记本')
        remember('2','A','2026年6月8日在车站买了地图')
        foreign=remember('3','B','2026年5月6日收到绿色行李箱')
        def sources(ctx):
            with service.store.engine() as engine:
                items=json.loads(engine.db.execute('SELECT items FROM my_receipts WHERE id=?',(ctx.receipt,)).fetchone()[0])
                out=set()
                for item in items:
                    row=engine.row(item['id']);assert row['revision']==item['revision']
                    out.update(json.loads(row['source_ids']))
                return out
        q='（提问时间：2026-07-01）5月6日我在书店买了什么？'
        ctx=service.context('demo','A',q,proactive=False)
        assert ctx.count and a in sources(ctx) and foreign not in sources(ctx)
        trace=factory.last_backend.index.last_trace.copy();assert trace['selected'].startswith('zh_')
        b=remember('4','A','松桥项目的负责人是林岚');c=remember('5','A','林岚在杭州工作')
        chain=service.context('demo','A','松桥项目的负责人在哪座城市工作？',proactive=False)
        assert sources(chain)=={b,c}
        service.forget('demo','A');assert not service.context('demo','A',q,proactive=False).count
        assert foreign in sources(service.context('demo','B',q,proactive=False))
    factory.close()
    write(LOG/'install.json',{'wheel':sha(wheel),'dependency':sha(baseline),'preset':factory.chinese_preset,'installed_import':True,
          'chinese_service_route':trace['selected'],'current_revision_receipts':True,'authorized_owner':True,'existing_kag':True,'forget':True})
if __name__=='__main__':main()

