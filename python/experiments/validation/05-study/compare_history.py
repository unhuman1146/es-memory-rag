"""Compare the two evidence lists for the same synthetic conversation."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from moyuan import HumanMessage, MemoryService

def run(folder):
    service = MemoryService(folder / 'moyuan.db')
    assert service.status()['version'] == '2.4.7'
    scope = 'companion'
    query = '住'
    inputs = [('甲','我住在北京'), ('甲','我现在住在上海'), ('甲','我住在广州吗？')]
    outputs = []
    with closing(sqlite3.connect(folder / 'history.db')) as history:
        history.execute('CREATE TABLE messages (seq INTEGER PRIMARY KEY, scope TEXT, author TEXT, body TEXT)')
        def compare(stage, who):
            matches = history.execute('SELECT body FROM messages WHERE scope=? AND author=? AND instr(body,?)>0 ORDER BY seq DESC LIMIT 10',
                                      (scope,who,query)).fetchall()
            answer = service.context(scope,who,query).text
            outputs.append(dict(stage=stage,author=who,query=query,history=[v[0] for v in matches],moyuan=answer))
        for idx, (who, text) in enumerate(inputs,1):
            history.execute('INSERT INTO messages VALUES (?,?,?,?)',(idx,scope,who,text))
            history.commit()
            result=service.ingest(HumanMessage('msg-'+str(idx),scope,who,text,1794355200+idx*60,session='s-'+str(idx)))
            assert result['status']=='queued' and service.drain()==1
            compare(idx,who)
        compare(4,'乙')
    return outputs

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with TemporaryDirectory() as t:
        outputs=run(Path(t))
    args.out.write_text(json.dumps(outputs,ensure_ascii=False,indent=2),encoding='utf-8')
    for row in outputs:
        print(row['stage'],row['history'], row['moyuan'].split('[记忆参考')[-1][-400:])
