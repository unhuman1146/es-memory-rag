"""Resolve the reference printed by 2.4.7 against a synthetic local archive."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import platform
import re
import sqlite3
from tempfile import TemporaryDirectory

from moyuan import HumanMessage, MemoryService
from moyuan.contracts import stable_id


def lookup(db, scope, author, source):
    row = db.execute(
        "SELECT payload FROM my_inbox WHERE owner=? AND key=? "
        "AND origin='human' AND status!='erased'",
        (stable_id(scope, author), source),
    ).fetchone()
    return json.loads(row[0]) if row else None


def run(path):
    scope, author = 'companion', '甲'
    service = MemoryService(path)
    version = service.status()['version']
    assert version == '2.4.7'
    lines = ['我住在北京', '我现在住在上海', '我住在广州吗？']
    records = []
    for i, line in enumerate(lines, 1):
        message = HumanMessage('msg-'+str(i), scope, author, line,
                               1794355200+i*60, session='s-'+str(i))
        result = service.ingest(message)
        assert result['status'] == 'queued' and service.drain() == 1
        records.append({'text': line, 'write_key': result['key']})
    context = service.context(scope, author, '住').text
    references = re.findall(r'来源：([0-9a-f]{64})',context)
    assert len(references) == 1
    source = references[0]
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)) as db:
        resolved = lookup(db, scope, author, source)
        other_author = lookup(db, scope, '乙', source)
        other_scope = lookup(db, 'other-scope', author, source)
        unknown_key = lookup(db, scope, author, '0'*64)
    assert '常住 上海' in context and source == records[1]['write_key']
    assert resolved and (resolved['text'],resolved['event_id'],resolved['session'],
                         resolved['scope'],resolved['author']) == (lines[1],'msg-2','s-2',scope,author)
    assert other_author is None and other_scope is None and unknown_key is None
    return {'version':version,'python':platform.python_version(),'sqlite':sqlite3.sqlite_version,
            'method':'MemoryService.context followed by owner-filtered, read-only SQLite archive lookup',
            'inputs':records,'context':context,'source_from_context':source,
            'archive_record':resolved,'other_author':other_author,
            'other_scope':other_scope,'unknown_key':unknown_key,'checks_passed':True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        result = run(Path(folder).resolve()/'synthetic.db')
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(result['source_from_context'], result['archive_record']['text'])
