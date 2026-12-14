from pathlib import Path
import shutil
root=Path('D:/moyuan-next-20261116');source=root/'moyuan-2.4.2'
notice='''## 墨渊 2.4.2 补充

新增可观察查询意图、排序分歧和探测证据特征，仅为结构化记忆训练新的路由与神经打分校准。2.4.1 的低成本固定排序器及顺序对话策略保留。最终评测逐条编码查询，并执行与在线请求相同的神经批次；上一轮已打开的测试已退役为开发材料，不再宣称盲测。

数值策略使用含 CC BY-NC 4.0 的公开开发数据，仅作为非商业评测附件，不随 wheel 安装。原始对话、测试问题和答案均不进入源码包。版本继续锁定 2.4.x；详细结果及门槛是否通过见 docs/EXPERT_RESULTS.md。

'''
for rel in ('NOTICE.md','src/moyuan/NOTICE.md'):
    p=source/rel;t=p.read_text(encoding='utf-8')
    if '## 墨渊 2.4.2 补充' not in t:
        first,rest=t.split('\n',1);p.write_text(first+'\n\n'+notice+rest.lstrip('\n'),encoding='utf-8')
shutil.copytree(root/'moyuan-2.4.1/benchmarks/experts',source/'benchmarks/experts-v241',dirs_exist_ok=True)
shutil.copy2(root/'moyuan-2.4.1/docs/EXPERT_RESULTS.md',source/'docs/EXPERT_RESULTS_2.4.1.md')
