"""Reconstruct the original 2.4.7 RC8 host without a separate Git checkout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    out = parser.parse_args().destination.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error('destination must be empty')
    inventory = json.loads((ROOT / 'docs/provenance/2.4.7-inputs.json').read_bytes())
    sources = {}
    for name, digest in inventory.items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise SystemExit(f'Invalid relative path {name}')
        overlay = ROOT / 'compat' / '2.4.7' / (name + '.orig')
        source = overlay if overlay.is_file() else ROOT / rel
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise SystemExit(f'2.4.7 input mismatch {name}')
        sources[name] = source
    if len(sources) != 163:
        raise SystemExit('Incomplete 2.4.7 inventory')
    for name, source in sources.items():
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as src, dest.open('xb') as dst:
            shutil.copyfileobj(src, dst)
    (out / 'docs/provenance').mkdir(parents=True, exist_ok=True)
    for name in ('LICENSE', 'NOTICE.md', 'docs/provenance/2.4.7-inputs.json'):
        shutil.copyfile(ROOT / name, out / name)
    print(f'Restored {len(sources)} verified inputs into {out}')


if __name__ == '__main__':
    main()
