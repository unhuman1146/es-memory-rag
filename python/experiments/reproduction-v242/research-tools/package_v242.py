"""Build a new release directory/ZIP and verify every payload, without replacing any previous release."""
from pathlib import Path
import base64
import csv
import hashlib
import io
import json
import shutil
import zipfile

import os
ROOT = Path(os.environ['MOYUAN_RELEASE_ROOT'])
SOURCE = Path(r'D:/moyuan-next-20261116/moyuan-2.4.2')
OUTPUT = ROOT / 'outputs'
RELEASE = OUTPUT / 'moyuan-2.4.2'
ARCHIVE = OUTPUT / 'moyuan-2.4.2-src.zip'
WHEEL_NAME = 'moyuan_memory-2.4.2-py3-none-any.whl'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    assert not RELEASE.exists() and not ARCHIVE.exists(), 'Versioned output already exists; do not overwrite.'
    assert RELEASE.resolve().parent == OUTPUT.resolve()
    original = {
        'moyuan-2.4.1-src.zip': 'c9fe7685f55b6a2517162b571c6249a0c301bf392df1f2a0b20860b760114e5d',
        'moyuan_memory-2.4.1-py3-none-any.whl': '800c009ae8c508ba79a16519d1777dc43e2401dd00ecd83c19bf508447f7436a',
        'moyuan-2.4.0-src.zip': '8e2831948d2da5deeac52e10e391bb145eaefd2c105d27fe575c1ef4ba9027b8',
        'moyuan_memory-2.4.0-py3-none-any.whl': '66c821a7ca859f4dda891274b471cf6e0494f1a783504922284f81872b69a390',
        'moyuan-2.2.1-src.zip': '85482286e6484b89ba0431c31e95f19955df1f73cea958c08def3caee352956c',
        'moyuan_memory-2.2.1-py3-none-any.whl': '00954526329a19cf76e9b959428f6c72e92ac6d241eb123ac9ba34428c6a54f2',
        'moyuan-2.3.0-src.zip': 'b01121b4e0fb7ca82d68aefb2e995b905d6097c940d4eed135585735a5464a9d',
        'moyuan_memory-2.3.0-py3-none-any.whl': '2f0134d46aea88e99486489a83c1171e3df1dff9e45343e6f64f0be40047ebd5'}
    assert all(digest(OUTPUT / name) == expected for name, expected in original.items())
    wheel = SOURCE / 'dist' / WHEEL_NAME
    source_files = [p for p in (SOURCE / 'src/moyuan').rglob('*') if p.is_file()
                    and '__pycache__' not in p.parts and p.suffix != '.pyc']
    with zipfile.ZipFile(wheel) as built:
        assert built.testzip() is None
        wheel_sources = {name for name in built.namelist() if name.startswith('moyuan/')}
        expected_sources = {p.relative_to(SOURCE / 'src').as_posix() for p in source_files}
        assert wheel_sources == expected_sources, (wheel_sources - expected_sources, expected_sources - wheel_sources)
        for path in source_files:
            assert built.read(path.relative_to(SOURCE / 'src').as_posix()) == path.read_bytes(), path
        assert b'Version: 2.4.2' in built.read('moyuan_memory-2.4.2.dist-info/METADATA').splitlines()
        record = csv.reader(io.StringIO(built.read('moyuan_memory-2.4.2.dist-info/RECORD').decode()))
        records = 0
        for name, encoded, size in record:
            if encoded:
                payload = built.read(name)
                hashed = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip('=')
                assert encoded == 'sha256=' + hashed and int(size) == len(payload), name
                records += 1
    validation = {'version': '2.4.2', 'wheel_sha256': digest(wheel),
                  'source_payload_files_compared': len(source_files), 'wheel_record_hashes_checked': records,
                  'wheel_crc_ok': True, 'all_package_python_resources_references_and_notice_match': True,
                  'original_2_2_1_artifacts_unchanged': original,
                  'source_scope': 'Source, baseline and new tests, original references, historical and new benchmark evidence, docs, tools, and final wheel.',
                  'excluded': ['build', '*.egg-info', '__pycache__', '.test-temp', '.pytest_cache', 'model weights', 'GroupAssistBench, REALTALK, PerLTQA and LongMemEval raw corpus/questions/labels', 'evaluation caches', 'databases', 'virtualenvs', 'temporary indexes']}
    write_json(SOURCE / 'package-validation.json', validation)
    excluded = {'build', '__pycache__', '.test-temp', '.pytest_cache', '.git'}
    selected = [p for p in SOURCE.rglob('*') if p.is_file()
                and not any(part in excluded or part.endswith('.egg-info') for part in p.relative_to(SOURCE).parts)
                and p.suffix not in ('.pyc', '.pyo') and p.name != 'SHA256SUMS.json']
    forbidden_suffixes = {'.db', '.sqlite', '.sqlite3', '.npy', '.npz', '.safetensors', '.pt', '.pth'}
    assert not [p for p in selected if p.suffix.lower() in forbidden_suffixes], 'Unexpected data/model/cache artifact in source package'
    RELEASE.mkdir(parents=False)
    for path in selected:
        target = RELEASE / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    checksums = {path.relative_to(RELEASE).as_posix(): digest(path)
                 for path in sorted(RELEASE.rglob('*')) if path.is_file()}
    write_json(RELEASE / 'SHA256SUMS.json', checksums)
    write_json(SOURCE / 'SHA256SUMS.json', checksums)
    prior_files = {p.relative_to(OUTPUT / 'moyuan-2.4.0').as_posix()
                   for p in (OUTPUT / 'moyuan-2.4.0').rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    final_files = {p.relative_to(RELEASE).as_posix() for p in RELEASE.rglob('*') if p.is_file()}
    previous_patch = OUTPUT / 'moyuan-2.4.1'
    previous_patch_files = {p.relative_to(previous_patch).as_posix() for p in previous_patch.rglob('*') if p.is_file()}
    historical_mapping = {}
    for path in (previous_patch / 'benchmarks/experts').rglob('*'):
        if path.is_file():
            old_rel = path.relative_to(previous_patch).as_posix()
            new_rel = 'benchmarks/experts-v241/' + path.relative_to(previous_patch / 'benchmarks/experts').as_posix()
            assert path.read_bytes() == (RELEASE / new_rel).read_bytes(), old_rel
            historical_mapping[old_rel] = new_rel
    with zipfile.ZipFile(ARCHIVE, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as packed:
        for path in sorted(RELEASE.rglob('*')):
            if path.is_file():
                packed.write(path, RELEASE.name + '/' + path.relative_to(RELEASE).as_posix())
    with zipfile.ZipFile(ARCHIVE) as packed:
        assert packed.testzip() is None
        assert len(packed.namelist()) == len(final_files)
        for name in packed.namelist():
            rel = Path(name).relative_to(RELEASE.name)
            assert packed.read(name) == (RELEASE / rel).read_bytes(), name
    for rel, expected in checksums.items():
        assert digest(RELEASE / rel) == expected, rel
    shutil.copy2(wheel, OUTPUT / WHEEL_NAME)
    result = {'version': '2.4.2', 'archive': str(ARCHIVE), 'archive_sha256': digest(ARCHIVE),
              'archive_crc_ok': True, 'archive_every_file_byte_equal': True,
              'file_count': len(final_files), 'manifest_files_checked': len(checksums),
              'wheel': str(OUTPUT / WHEEL_NAME), 'wheel_sha256': digest(wheel),
              'added_since_2_4_0': sorted(final_files - prior_files),
              'omitted_since_2_4_0': sorted(prior_files - final_files),
              'added_since_2_4_1': sorted(final_files - previous_patch_files),
              'omitted_since_2_4_1': sorted(previous_patch_files - final_files),
              'historical_2_4_1_evidence_preserved_byte_for_byte': historical_mapping,
              'old_artifacts_still_unchanged': all(digest(OUTPUT / name) == expected for name, expected in original.items())}
    write_json(OUTPUT / 'moyuan-2.4.2-artifacts.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
