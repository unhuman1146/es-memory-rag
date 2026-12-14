"""Recompute per-history cumulative usage from saved REALTALK results."""
from collections import defaultdict
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / 'data/realtalk10.json').read_text(encoding='utf8'))
    fields = ('system','conversation','queries','correct','reader_in','reader_out',
              'judge_in','judge_out','retrieval_seconds','first_setup_seconds','setup_values')
    target = ROOT / 'reports/realtalk-cumulative-usage.csv'
    with target.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for system in ('v3-4k','rageq4k','full'):
            overall = defaultdict(float)
            for history in data:
                name = history['sample_id']
                totals = defaultdict(int)
                setups = set()
                for i in range(len(history['qa'])):
                    path = ROOT / 'runs/realtalk' / system / f'{name}-q{i}.json'
                    r = json.loads(path.read_text(encoding='utf8'))
                    assert r['conv'] == name and r['question'] == history['qa'][i]['question']
                    setup = r['info']['setup_seconds']
                    if i == 0:
                        first = setup
                    setups.add(setup)
                    for k in ('reader_in','reader_out','judge_in','judge_out'):
                        totals[k] += r['tokens'][k]
                    totals['correct'] += int(r['correct'])
                    totals['retrieval_seconds'] += r['info']['seconds']
                    writer.writerow(dict(totals, system=system,conversation=name, queries=i+1,
                                    first_setup_seconds=first,setup_values=len(setups)))
                for k,v in totals.items():
                    overall[k] += v
                overall['q'] += len(history['qa'])
                overall['first_setup_seconds'] += first
            print(system, dict(overall))


if __name__ == '__main__':
    main()
