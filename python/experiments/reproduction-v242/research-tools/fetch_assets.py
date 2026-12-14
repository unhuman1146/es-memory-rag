import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HOME'] = str(ROOT / 'hf-cache')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '90'
from huggingface_hub import snapshot_download

SOURCES = [
    ('dataset', 'tencent/GroupAssistBench', 'a96fc4fd42352efbaf90544c3cfd7a454aba089c',
     ROOT / 'data/groupassist', ['README.md', 'LICENSE_Dataset.txt', 'dataset/contexts.json',
                               'dataset/cutoffs.json', 'dataset/dataset_meta.json', 'dataset/items.jsonl', 'dataset/manifest.json']),
    ('model', 'Qwen/Qwen3-Embedding-0.6B', '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
     ROOT / 'models/Qwen3-Embedding-0.6B', ['*.json', '*.txt', '*.safetensors', 'README.md']),
    ('model', 'Qwen/Qwen3-Reranker-0.6B', 'e61197ed45024b0ed8a2d74b80b4d909f1255473',
     ROOT / 'models/Qwen3-Reranker-0.6B', ['*.json', '*.txt', '*.safetensors', '*.jinja', 'README.md']),
]

def fetch(source):
    kind, repo, revision, target, patterns = source
    snapshot_download(repo, repo_type=kind, revision=revision, local_dir=str(target),
                      allow_patterns=patterns, max_workers=3, token=False)
    files = {}
    for path in sorted(target.rglob('*')):
        if path.is_file() and '.cache' not in path.parts:
            sha = hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(1024*1024), b''):
                    sha.update(block)
            files[path.relative_to(target).as_posix()] = {'sha256': sha.hexdigest(), 'bytes': path.stat().st_size}
    result = {'repo': repo, 'revision': revision, 'repo_type': kind, 'files': files}
    (target / 'asset-manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'downloaded': repo, 'bytes': sum(x['bytes'] for x in files.values())}), flush=True)
    return result

if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(fetch, SOURCES))
    (ROOT / 'runs/assets.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
