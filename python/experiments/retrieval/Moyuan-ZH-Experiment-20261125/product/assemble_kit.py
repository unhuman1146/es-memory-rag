"""Bundle the three small runtime wheels and verify an offline installation of the full set."""
import os
from pathlib import Path
import subprocess
import sys
import zipfile
from bench_zh import BASE, LOG, PREVIOUS, ROOT, TMP, read, sha, write
def main():
    host,=(BASE.parents[1]/'evidence/dist').glob('moyuan_memory-2.4.7-*.whl')
    graph,=PREVIOUS.glob('*.whl');chinese,=(ROOT/'product').glob('*.whl')
    install=read(LOG/'install.json')
    assert sha(chinese)==install['wheel'] and sha(graph)==install['dependency']
    assert sha(host)==read(PREVIOUS.parent/'logs/freeze.json')['wheel']
    wheels=(host,graph,chinese);kit=ROOT/'product/墨渊-2.4.7-中文检索实验包.zip'
    guide=('# 墨渊 2.4.7 中文检索实验包\n\n在已有 PyTorch、Transformers、NumPy、jieba 和原墨渊检索依赖的 Python 3.11 环境，解压后运行\n\n'
           '    python -m pip install --no-index --no-deps --find-links . moyuan-chinese-memory==0.1.0 moyuan-kag-preview==0.1.0 moyuan-memory==2.4.7\n\n'
           '使用环境原有的本地 Qwen3-Embedding-0.6B、Qwen3-Reranker-0.6B 和墨渊 2.4.2 冻结排序策略。模型权重和运行环境单独提供。保留原宿主的数据目录与用户隔离设置。\n\n'
           '    from moyuan_chinese_memory import ChineseMemoryFactory\n'
           '    from moyuan import MemoryService\n\n'
           '    factory = ChineseMemoryFactory.from_config({\n'
           '        "embedding_path": "你的嵌入模型目录",\n'
           '        "reranker_path": "你的重排模型目录",\n'
           '        "policy_path": "你的 frozen-policy.json 路径",\n'
           '        "device": "cuda",\n'
           '    })\n'
           '    service = MemoryService("独立实验.db", adapter_factory=factory,\n'
           '                            erasure_backend_id="local:chinese-preview")\n\n'
           f'中文默认预算配置为 {install["preset"]}。真实宿主测试包含来源回执、用户隔离和遗忘。英文查询沿用原路由。\n')
    with zipfile.ZipFile(kit,'x',zipfile.ZIP_DEFLATED) as z:
        for w in wheels:z.write(w,w.name)
        z.writestr('使用说明.md',guide.encode())
    target=TMP/'kit-test';payload=TMP/'kit-payload';payload.mkdir()
    with zipfile.ZipFile(kit) as z:
        assert z.testzip() is None
        for w in wheels:
            (payload/w.name).write_bytes(z.read(w.name));assert sha(payload/w.name)==sha(w)
    subprocess.run([sys.executable,'-B','-m','pip','install','--no-index','--no-deps','--no-compile','--no-cache-dir','--find-links',str(payload),'--target',str(target),
                    'moyuan-chinese-memory==0.1.0','moyuan-kag-preview==0.1.0','moyuan-memory==2.4.7'],check=True,
                   env=dict(os.environ,PIP_DISABLE_PIP_VERSION_CHECK='1'))
    cmd=("import os,sys,pathlib; t=pathlib.Path(os.environ['MOYUAN_INSTALL_TEST']);sys.path.insert(0,str(t));"
         "import moyuan,moyuan_kag_learned,moyuan_chinese,moyuan_chinese_memory as c;"
         "assert all(t in pathlib.Path(m.__file__).parents for m in (moyuan,moyuan_kag_learned,moyuan_chinese,c));"
         "assert c.ChineseMemoryFactory.chinese_preset==os.environ['MOYUAN_INSTALL_PRESET']")
    subprocess.run([sys.executable,'-B','-c',cmd],cwd=TMP,env=dict(os.environ,MOYUAN_INSTALL_TEST=str(target),MOYUAN_INSTALL_PRESET=install['preset']),check=True)
    write(LOG/'kit.json',{'archive':sha(kit),'wheel_count':3,'offline_install_verified':True,'weights_included':False})
if __name__=='__main__':main()

