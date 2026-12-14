"""Four retrieval contexts for the same synthetic messages. No response generation."""
import argparse
import hashlib
import json
import platform
import re
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoModel, AutoTokenizer
from compare_history import run as run_history

REPO = 'Qwen/Qwen3-Embedding-0.6B'
REV = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
INSTRUCTION = 'Given a query, retrieve relevant passages that answer the query'
SCOPE = 'companion'
MESSAGES = ['我住在北京', '我现在住在上海', '我住在广州吗？']


def update_files(home, session, text):
    home.mkdir(parents=True, exist_ok=True)
    recent = home / 'recent.txt'
    earlier = home / 'summaries.txt'
    if recent.exists():
        with earlier.open('a', encoding='utf-8') as dst:
            dst.write(recent.read_text(encoding='utf-8') + '\n')
    recent.write_text(f'{session} {text}', encoding='utf-8')
    # One turn per session: keep the prior turn verbatim as an extractive summary.
    # Only a declarative, first-person residence statement replaces the profile.
    if re.fullmatch(r'我(?:现在)?住在[^？?。！!吗]+[。]?', text):
        (home / 'profile.txt').write_text(text, encoding='utf-8')


def read_files(home):
    sections = []
    for name, label in [('profile', '档案'), ('summaries', '已结束会话摘要'), ('recent', '最近会话')]:
        item = home / (name + '.txt')
        if item.exists():
            sections.append(f'【{label}】\n' + item.read_text(encoding='utf-8').rstrip('\n'))
    return '\n'.join(sections)


def experiment(root, model_dir):
    filename = Path(__file__).with_name('four-model-lock.json')
    lock = json.loads(filename.read_text(encoding='utf-8'))
    assert lock['repo'] == REPO and lock['revision'] == REV
    for name, expected in lock['files'].items():
        with (model_dir / name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected['sha256']:
                raise ValueError(f'Model file differs: {name}')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side='left')
    net = AutoModel.from_pretrained(model_dir, local_files_only=True, dtype=torch.float32,
                                    attn_implementation='eager').to('cpu').eval()
    torch.set_num_threads(4)

    @torch.inference_mode()
    def vector(text):
        tokens = tok(text, return_tensors='pt', truncation=True, max_length=512)
        last = net(**tokens).last_hidden_state[:, -1, :]
        return torch.nn.functional.normalize(last, dim=1)[0]

    legacy = run_history(root)
    query = '住'
    query_vector = vector(f'Instruct: {INSTRUCTION}\nQuery:{query}')
    owner_index = {}
    rows = []
    for step, original in enumerate(legacy, 1):
        user = original['author']
        assert original['query'] == query and original['stage'] == step
        home = root / 'files' / SCOPE / user
        chunks = owner_index.setdefault((SCOPE, user), [])
        if step <= len(MESSAGES):
            text = MESSAGES[step-1]
            assert user == '甲' and original['history'][0] == text
            update_files(home, f's-{step}', text)
            chunks.append((step, text, vector(text)))
        else:
            assert user == '乙' and original['history'] == []
        ranked = sorted([{'id':i, 'text':t, 'cosine':float(torch.dot(query_vector,v))}
                         for i,t,v in chunks], key=lambda x:(-x['cosine'],x['id']))[:3]
        rows.append({'stage':step, 'author':user, 'scope':SCOPE, 'query':query,
                     'file_context':read_files(home), 'keyword_context':'\n'.join(original['history']),
                     'rag_context':'\n'.join(x['text'] for x in ranked), 'rag_hits':ranked,
                     'moyuan_context':original['moyuan']})
    return {'messages':MESSAGES, 'query':query,'model':REPO,'revision':REV,
            'query_instruction':INSTRUCTION,'top_k':3,'chunk':'one human message',
            'cosine':'normalized last token, CPU float32','python':platform.python_version(),
            'packages':{k:metadata.version(k) for k in ['torch','transformers','tokenizers','moyuan-memory']},
            'stages':rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        result = experiment(Path(folder), args.model_dir)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
