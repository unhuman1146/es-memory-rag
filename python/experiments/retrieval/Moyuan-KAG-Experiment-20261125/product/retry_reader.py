"""Resume the frozen OpenCode answer audit after quota becomes available.
Set MOYUAN_OPENCODE to an installed official CLI. Uses the previously committed rankings.
"""
from datetime import datetime, timezone
import os
import shutil
from experiment_common import LOG, ROOT, TMP, environment, read, sha, write
from challenge import generate
def main():
    if not os.environ.get('MOYUAN_OPENCODE') and not shutil.which('opencode'):
        raise RuntimeError('Set MOYUAN_OPENCODE to the official OpenCode CLI path.')
    if TMP.exists() or (LOG/'reader-committed.json').exists():
        raise RuntimeError('A run is active or a completed answer report already exists.')
    assert TMP.resolve().parent==ROOT.resolve() and TMP.name=='scratch'
    TMP.mkdir()
    try:
        environment()
        docs,items,gold=generate()
        for name,value in [('challenge-docs.json',docs),('challenge-queries.json',items),('challenge-gold.json',gold)]:
            write(TMP/name,value)
            assert sha(TMP/name)==read(LOG/'freeze.json')['challenge_hashes'][name]
        import answer_eval
        attempt = LOG / 'reader-attempts' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        attempt.mkdir(parents=True)
        def record(path, value):
            if path.name not in {'reader-committed.json','reader-results.json'}:
                raise ValueError(path.name)
            write(attempt/path.name, value)
        answer_eval.write = record
        answer_eval.main()
        committed = read(attempt/'reader-committed.json')
        if committed['complete']:
            write(LOG/'reader-results.json', read(attempt/'reader-results.json'))
            write(LOG/'reader-committed.json', committed)
        print(f'{len(committed["outputs"])} / {committed["requested_unique"]} reader outputs, saved in {attempt}')
    finally:
        shutil.rmtree(TMP)
if __name__=='__main__':main()

