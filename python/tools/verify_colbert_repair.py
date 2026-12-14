"""Read-only model/index repair checks; no downloads or index mutations.

Run in a colbert-ai 0.2.22 environment with --checkpoint and --index-root.
The index root must contain the existing synthetic contrastive-real index
with the 100 passages specified below. This script never builds an index.
CPU native-search fallbacks exist only in this process and are explicitly
reported. They preserve two-stage centroid filtering; no candidate bypass.
"""
from contextlib import ExitStack
from datetime import datetime, timezone
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
import hashlib
import importlib.metadata
import json
import math
import sys

PRODUCT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--index-root', type=Path, required=True)
parser.add_argument('--output', type=Path, default=PRODUCT / 'benchmarks/colbert_repair_evidence.json')
args = parser.parse_args()
sys.path.insert(0, str(PRODUCT / 'src'))
import torch
from moyuan import (ColBERTBackend, ColBERTSearcherBackend, ColBERTServiceBackend,
                    TransformersColBERTEncoder, ColBERTError,
                    AdaptiveRetrievalController, RetrievalBudget)

checkpoint_path = args.checkpoint.resolve()
index_root = args.index_root.resolve()
encoder = TransformersColBERTEncoder(str(checkpoint_path), device='cpu', max_length=64)
query = 'late interaction retriever'
q = encoder.encode_queries([query])
d = encoder.encode_documents(['late interaction retrieval.', 'graph communities'])
checkpoint = encoder._checkpoint
qids, _ = checkpoint.query_tokenizer.tensorize([query])
dids, _ = checkpoint.doc_tokenizer.tensorize(['late interaction retrieval.'])
assert len(q[0]) == 32 and len(q[0][0]) == len(d[0][0]) == 128
assert qids[0, 1].item() != dids[0, 1].item()
assert len(d[0]) < len(dids[0])
assert q[0] == checkpoint.queryFromText([query])[0].tolist()
weights = torch.load(checkpoint_path / 'pytorch_model.bin', map_location='cpu', weights_only=True)
assert torch.equal(checkpoint.linear.weight.cpu(), weights['linear.weight'])
projection_digest = hashlib.sha256(checkpoint.linear.weight.detach().numpy().tobytes()).hexdigest()
del weights
local_backend = ColBERTBackend(encoder, [
    {'id': 'target', 'text': 'late interaction retriever token-level MaxSim'},
    {'id': 'distractor', 'text': 'graph communities and entity relationships'},
])
local_hits = local_backend.search(query, limit=2)
assert local_hits[0]['id'] == 'target'

from colbert.modeling.colbert import ColBERT
from colbert.search.strided_tensor import StridedTensor
from colbert.search.index_storage import IndexScorer
from colbert.infra import ColBERTConfig
import colbert.searcher as searcher_module


def segmented_maxsim(scores, lengths):
    values, offset = [], 0
    for n in lengths.tolist():
        values.append(scores[offset:offset + int(n)].max(dim=0).values.sum())
        offset += int(n)
    return torch.stack(values)


def gather(tensor, offsets, lengths):
    parts = [tensor[int(o):int(o) + int(n)] for o, n in zip(offsets.tolist(), lengths.tolist())]
    return torch.cat(parts) if parts else tensor[:0]


filter_counts = []


def filter_pids(pids, centroid_scores, codes, doclens, offsets, idx, ndocs):
    # Port of official filter_pids.cpp: pruned MaxSim -> ndocs, then full
    # centroid MaxSim -> ndocs // 4. C++ pair ordering breaks ties by pid.
    def select(ids, allowed, limit):
        ranked = []
        for pid in ids.tolist():
            selected = codes[int(offsets[pid]):int(offsets[pid] + doclens[pid])].long()
            selected = torch.unique(selected[allowed[selected]])
            if len(selected):
                score = centroid_scores[selected].max(dim=0).values.sum().item()
            else:
                score = -9999.0 * centroid_scores.shape[1]
            ranked.append((score, pid))
        ranked.sort(reverse=True)
        return torch.tensor([pid for _, pid in ranked[:limit]], dtype=pids.dtype)
    first = select(pids, idx, ndocs)
    final = select(first, torch.ones_like(idx, dtype=torch.bool), ndocs // 4)
    filter_counts.append({'input': len(pids), 'first': len(first), 'final': len(final), 'ndocs': ndocs})
    return final


def decompress(pids, doclens, offsets, bucket_weights, reversed_bit_map, lookup,
               residuals, codes, centroids, dim, nbits):
    lens, offs = doclens[pids.long()].long(), offsets[pids.long()].long()
    code_rows, packed = gather(codes, offs, lens), gather(residuals, offs, lens)
    out = centroids[code_rows.long()].float()
    reversed_bits = reversed_bit_map[packed.long()]
    buckets = lookup[reversed_bits.long()].reshape(reversed_bits.shape[0], -1)
    return out.add_(bucket_weights[buckets.long()])


synthetic_pids = torch.arange(12, dtype=torch.int32)
synthetic_filtered = filter_pids(
    synthetic_pids, torch.tensor([[float(i), float(i + 1)] for i in range(12)]),
    torch.arange(12), torch.ones(12, dtype=torch.int64), torch.arange(12),
    torch.ones(12, dtype=torch.bool), 8)
assert synthetic_filtered.tolist() == [11, 10]
assert filter_counts[0] == {'input': 12, 'first': 8, 'final': 2, 'ndocs': 8}


docs = [f'ColBERT late interaction retriever token-level maxsim target passage {i}.' for i in range(10)]
docs += [f'GraphRAG graph communities and entity relationships distractor {i}.' for i in range(30)]
docs += [f'RAPTOR recursive summary tree retrieval distractor {i}.' for i in range(30)]
docs += [f'Generic document about software engineering topic {i}.' for i in range(30)]
config = ColBERTConfig(dim=128, query_maxlen=32, doc_maxlen=64, nbits=1,
                       gpus=0, root=str(index_root), index_root=str(index_root),
                       experiment='verified', avoid_fork_if_possible=True)

with ExitStack() as stack:
    # Official methods and index remain intact. Replace just unavailable
    # extension entrypoints, plus use our encoding-only official Checkpoint.
    stack.enter_context(patch.object(searcher_module, 'Checkpoint',
                                    lambda *args, **kwargs: checkpoint))
    for cls in (ColBERT, StridedTensor, IndexScorer):
        stack.enter_context(patch.object(cls, 'try_load_torch_extensions', lambda *args: None))
    for cls, name, fn in (
        (ColBERT, 'segmented_maxsim', segmented_maxsim),
        (StridedTensor, 'segmented_lookup', lambda t, p, lengths, offsets: gather(t, offsets, lengths)),
        (IndexScorer, 'filter_pids', filter_pids),
        (IndexScorer, 'decompress_residuals', decompress),
    ):
        stack.enter_context(patch.object(cls, name, staticmethod(fn), create=True))
    backend = ColBERTSearcherBackend(index=str(index_root / 'contrastive-real'),
                                    collection=docs, checkpoint=str(checkpoint_path), config=config)
    searcher_hits = backend.search(query, limit=10)
    expanded_hits = backend.search('exact late interaction retriever', limit=24)
    assert expanded_hits
    assert searcher_hits and all(hit['text'] == docs[int(hit['id'])] for hit in searcher_hits)
    controller = AdaptiveRetrievalController({'hybrid': backend, 'colbert': backend},
                                             budget=RetrievalBudget(max_rounds=1))
    report = controller.retrieve('exact late interaction retriever')
    evidence = report['evidence']
    assert evidence and all(item.text == docs[int(item.id)] for item in evidence), report

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = parse_qs(urlsplit(self.path).query)
            text, k = parsed['query'][0], int(parsed['k'][0])
            pids, ranks, scores = backend._searcher.search(text, k=k)
            probs = [math.exp(score - max(scores)) for score in scores]
            topk = [{'pid': pid, 'rank': rank, 'score': score, 'text': docs[pid], 'prob': prob / sum(probs)}
                    for pid, rank, score, prob in zip(pids, ranks, scores, probs)]
            body = json.dumps({'query': text, 'topk': topk}).encode()
            requests.append({'path': urlsplit(self.path).path, 'query': text, 'k': k})
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args): pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = ColBERTServiceBackend('http://127.0.0.1:' + str(server.server_port),
                                      path='/api/search', method='GET')
        http_hits = client.search(query, limit=10)
        assert http_hits and http_hits[0]['text'] == searcher_hits[0]['text']
        assert http_hits[0]['metadata']['rank'] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


evidence = {
    'purpose': 'repair regression and integration verification, not a quality benchmark',
    'verified_at_utc': datetime.now(timezone.utc).isoformat(),
    'adapter_sha256': sha256(PRODUCT / 'src/moyuan/adapters/colbert.py'),
    'reproduction_script': 'tools/verify_colbert_repair.py',
    'reproduction_script_sha256': sha256(Path(__file__)),
    'reproduction_command': 'python tools/verify_colbert_repair.py --checkpoint <local-colbertv2.0> --index-root <existing-synthetic-index-root>',
    'checkpoint_weights_sha256': sha256(checkpoint_path / 'pytorch_model.bin'),
    'index_fingerprints': {str(path.relative_to(index_root / 'contrastive-real')): sha256(path)
                           for path in sorted((index_root / 'contrastive-real').rglob('*')) if path.is_file()},
    'runtime': {p: importlib.metadata.version(p) for p in ('colbert-ai', 'torch', 'transformers')},
    'device': 'cpu',
    'checkpoint': 'colbert-ir/colbertv2.0 (existing local checkpoint)',
    'projection_shape': list(checkpoint.linear.weight.shape),
    'projection_matches_checkpoint_weights': True,
    'projection_sha256': projection_digest,
    'query_shape': [len(q[0]), len(q[0][0])],
    'document_shape_after_punctuation_mask': [len(d[0]), len(d[0][0])],
    'marker_ids': {'query': qids[0, 1].item(), 'document': dids[0, 1].item()},
    'official_query_method_exact_match': True,
    'local_backend_hits': local_hits,
    'searcher_class': type(backend._searcher).__module__ + '.' + type(backend._searcher).__name__,
    'searcher_hits': searcher_hits,
    'controller_passage_hydration_verified': True,
    'requested_24_hits_on_small_index_actual_count': len(expanded_hits),
    'http_requests': requests,
    'http_hits': http_hits,
    'cpu_search_compatibility': {
        'scope': 'this verification subprocess only; installed package and index unchanged',
        'patched_entrypoints': ['Checkpoint construction via product encoding shim',
                                'segmented_maxsim', 'segmented_lookup', 'decompress_residuals',
                                'filter_pids (two-stage centroid filtering, no bypass)'],
        'native_kernel_parity': 'not certified; PyTorch ports used because Windows lacks native extensions',
        'filter_counts': filter_counts,
        'synthetic_filter_cutoff_test': {'input': 12, 'ndocs': 8, 'first_stage': 8,
                                        'final_stage': 2, 'kept_pids': synthetic_filtered.tolist()},
    },
    'limits': ['100-document synthetic existing index; integration smoke only',
               'HTTP is a live loopback server matching official topk protocol, not a production deployment',
               'stock compiled Searcher and GPU execution were not verified'],
}
destination = args.output
destination.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps({'evidence': str(destination), 'query_shape': evidence['query_shape'],
                  'searcher_hits': len(searcher_hits), 'http_hits': len(http_hits),
                  'passage_hydration': True}, ensure_ascii=False))
