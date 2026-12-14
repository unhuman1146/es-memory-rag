"""Run after installing the 2.4.7 wheel. All participants and facts are fictional."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from moyuan import HumanMessage, MemoryService

with TemporaryDirectory() as folder:
    db = Path(folder) / 'case.db'
    service = MemoryService(db)
    for idx, (session, text) in enumerate([
        ('week-1', '我住在北京'), ('week-2', '我现在住在上海'),
    ]):
        service.ingest(HumanMessage(str(idx), 'class', 'A', text, 1794355200 + 604800 * idx, session=session))
        service.drain()
    service = MemoryService(db)
    result = {key: service.context('class', key, '常住').text for key in ('A', 'B')}
    assert '上海' in result['A'] and '北京' not in result['A']
    assert all(city not in result['B'] for city in ('北京', '上海'))
    print(json.dumps({'version': service.status()['version'], 'query': '常住', 'context': result},
                     ensure_ascii=False, indent=2))

