"""Download pinned public evaluation assets into an explicit external directory.

Requires huggingface-hub. Dataset use is governed by CC BY-NC 4.0, separately
from this project's code license. Downloads are explicit, never at import time.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

MODELS={
    'Qwen3-Embedding-0.6B':('97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
        '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd'),
    'Qwen3-Reranker-0.6B':('e61197ed45024b0ed8a2d74b80b4d909f1255473',
        '27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b'),
}

def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--models',action='store_true')
    parser.add_argument('--dataset-noncommercial',action='store_true',
                        help='download GroupAssistBench for CC BY-NC 4.0 compliant use')
    args=parser.parse_args()
    if not (args.models or args.dataset_noncommercial):parser.error('select assets to download')
    root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HOME']=str(root/'hf-cache')
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
    os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    from huggingface_hub import snapshot_download
    jobs=[]
    if args.models:
        jobs.extend(('model','Qwen/'+name,revision,root/'models'/name,
                     ['*.json','*.txt','*.safetensors','*.jinja','README.md','LICENSE'],expected)
                    for name,(revision,expected) in MODELS.items())
    if args.dataset_noncommercial:
        jobs.append(('dataset','tencent/GroupAssistBench','a96fc4fd42352efbaf90544c3cfd7a454aba089c',
            root/'data/groupassist',['README.md','LICENSE_Dataset.txt','dataset/contexts.json',
            'dataset/cutoffs.json','dataset/items.jsonl','dataset/dataset_meta.json','dataset/manifest.json'],None))
    for kind,repo,revision,target,patterns,expected in jobs:
        snapshot_download(repo,repo_type=kind,revision=revision,local_dir=str(target),
                          allow_patterns=patterns,token=False,max_workers=3)
        if expected and digest(target/'model.safetensors')!=expected:
            raise ValueError('official model LFS SHA256 mismatch: '+repo)
        files={p.relative_to(target).as_posix():{'bytes':p.stat().st_size,'sha256':digest(p)}
               for p in target.rglob('*') if p.is_file() and '.cache' not in p.parts
               and p.name!='asset-manifest.json'}
        (target/'asset-manifest.json').write_text(json.dumps(
            {'repo':repo,'revision':revision,'files':files},indent=2),encoding='utf-8')
        print(json.dumps({'repo':repo,'revision':revision,'files':len(files)},ensure_ascii=False))

if __name__=='__main__':main()
