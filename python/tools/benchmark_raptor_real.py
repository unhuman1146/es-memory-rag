"""Reproduce real MiniLM RAPTOR, product adapter, leaf recall, and save/reload.

Requires the separately installed official RAPTOR checkout and its dependencies.
No model download occurs. The four hand-labeled queries are a tiny fixture, not a
blind quality benchmark. Leaf-only Recall@4 is distinct from collapsed-tree smoke.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

SENTENCES = [
    'RAPTOR builds a hierarchical tree by clustering text chunks and summarizing each cluster.',
    'The tree retriever can search different abstraction layers and then collapse the evidence.',
    'GraphRAG enriches retrieval with entities and relationships extracted from a corpus.',
    'ColBERT uses late interaction and token-level MaxSim to match a question to passages.',
    'A production aggregate can route a query to dense, sparse, graph, tree, and late-interaction paths.',
    'Hybrid retrieval should preserve provenance and expose which backend contributed evidence.',
    'Local deterministic models make this benchmark repeatable without sending corpus data to a provider.',
    'The final answer must state the selected evidence and the runtime mode used for the query.',
]
CASES = [
    ('Which component builds a hierarchical tree by clustering and summarizing text chunks?', 'raptor', 0),
    ('What does GraphRAG enrich retrieval with?', 'entities', 2),
    ('What mechanism does ColBERT use to match passages?', 'maxsim', 3),
    ('What should a production aggregate preserve?', 'provenance', 5),
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalize(text):
    return re.sub(r'\s+', ' ', text).strip().rstrip('.').casefold()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raptor-root', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    args.raptor_root = args.raptor_root.resolve()
    args.model_dir = args.model_dir.resolve()
    model_file = args.model_dir / 'model.safetensors'
    if not model_file.is_file() or not (args.raptor_root / 'raptor').is_dir():
        parser.error('existing local model.safetensors and official RAPTOR checkout are required')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.path.insert(0, str(args.raptor_root))
    import tiktoken
    from raptor import (BaseQAModel, BaseSummarizationModel, ClusterTreeConfig,
                        RetrievalAugmentation, RetrievalAugmentationConfig, SBertEmbeddingModel)
    product_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(product_root / 'src'))
    from moyuan import graph_raptor as product_raptor
    adapter_path = Path(product_raptor.__file__).resolve()
    if adapter_path != (product_root / 'src/moyuan/graph_raptor.py').resolve():
        raise RuntimeError('benchmark must exercise the adjacent product source, not an installed copy')

    class ExtractiveSummary(BaseSummarizationModel):
        def summarize(self, context, max_tokens=150):
            sentences = [part.strip() for part in context.replace('\n', ' ').split('.') if part.strip()]
            return '. '.join(sentences[:3])[:max(80, int(max_tokens) * 5)]

    class ExtractiveQA(BaseQAModel):
        def answer_question(self, context, question):
            return 'local-extractive::' + context.split('.')[0].strip()

    tokenizer = tiktoken.get_encoding('cl100k_base')
    embedding = SBertEmbeddingModel(str(args.model_dir))
    tree_config = ClusterTreeConfig(
        reduction_dimension=2, tokenizer=tokenizer, max_tokens=28, num_layers=2,
        threshold=0.1, top_k=3, selection_mode='top_k', summarization_length=60,
        summarization_model=ExtractiveSummary(), embedding_models={'SBERT_LOCAL': embedding},
        cluster_embedding_model='SBERT_LOCAL')
    config = RetrievalAugmentationConfig(
        tree_builder_config=tree_config, qa_model=ExtractiveQA(), tr_tokenizer=tokenizer,
        tr_top_k=4, tr_selection_mode='top_k', tr_context_embedding_model='SBERT_LOCAL',
        tr_embedding_model=embedding)
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    ra = RetrievalAugmentation(config=config)
    ra.add_documents('\n'.join(SENTENCES))
    build_seconds = time.perf_counter() - started
    product_backend = product_raptor.RaptorBackend(engine=ra)
    leaf_ids = {}
    for index, sentence in enumerate(SENTENCES):
        matches = [node.index for node in ra.tree.leaf_nodes.values()
                   if normalize(sentence) in normalize(node.text)]
        if len(matches) != 1:
            raise ValueError(f'fixture sentence {index} must match exactly one leaf, got {matches}')
        leaf_ids[index] = matches[0]
    rows = []
    for question, keyword, sentence_id in CASES:
        context, layers = ra.retrieve(question, top_k=4, max_tokens=300,
                                      return_layer_information=True)
        leaf_context, leaf_layers = ra.retrieve(question, start_layer=0, num_layers=1,
                                                top_k=4, collapse_tree=False,
                                                return_layer_information=True)
        relevant = {leaf_ids[sentence_id]}
        retrieved = [item['node_index'] for item in leaf_layers]
        if len(retrieved) > 4 or any(item['layer_number'] != 0 for item in leaf_layers):
            raise ValueError('leaf-only retrieval did not obey the evaluation boundary')
        # The product calls the official engine with its default token budget.
        # Compare those exact public parameters, separately from the 300-token smoke.
        official_context, official_layers = ra.retrieve(question, top_k=4)
        product_hits = product_backend.search(question, limit=4)
        product_nonempty = bool(product_hits) and all(
            isinstance(hit.get('text'), str) and bool(hit['text'].strip()) for hit in product_hits)
        product_matches_official = (len(product_hits) == 1 and product_nonempty
                                    and product_hits[0]['text'] == official_context.strip())
        product_layers_match = (len(product_hits) == 1
                                and product_hits[0].get('metadata', {}).get('layer_information') == official_layers)
        rows.append({'question': question, 'expected_term': keyword,
                     'keyword_present_in_collapsed_context': keyword in context.casefold(),
                     'collapsed_context': context, 'collapsed_nodes': layers,
                     'relevant_sentence_ids': [sentence_id], 'relevant_leaf_ids': sorted(relevant),
                     'retrieved_leaf_ids': retrieved, 'leaf_context': leaf_context,
                     'leaf_recall_at_4': len(relevant.intersection(retrieved)) / len(relevant),
                     'product_adapter': {'official_default_context': official_context,
                                         'official_default_layers': official_layers,
                                         'results': product_hits,
                                         'nonempty_body': product_nonempty,
                                         'matches_official_context': product_matches_official,
                                         'matches_official_layers': product_layers_match}})
    with tempfile.TemporaryDirectory(prefix='moyuan-raptor-roundtrip-') as tmp:
        tree_path = Path(tmp) / 'tree.pkl'
        ra.save(str(tree_path))
        restored = RetrievalAugmentation(config=config, tree=str(tree_path))
        restored_backend = product_raptor.RaptorBackend(engine=restored)
        for row in rows:
            context, layers = restored.retrieve(row['question'], top_k=4, max_tokens=300,
                                                return_layer_information=True)
            leaf_context, leaf_layers = restored.retrieve(row['question'], start_layer=0, num_layers=1,
                                                          top_k=4, collapse_tree=False,
                                                          return_layer_information=True)
            row['reload_matches'] = (context == row['collapsed_context']
                                     and layers == row['collapsed_nodes']
                                     and leaf_context == row['leaf_context']
                                     and [item['node_index'] for item in leaf_layers] == row['retrieved_leaf_ids'])
            official_restored_context, official_restored_layers = restored.retrieve(row['question'], top_k=4)
            restored_hits = restored_backend.search(row['question'], limit=4)
            restored_nonempty = bool(restored_hits) and all(
                isinstance(hit.get('text'), str) and bool(hit['text'].strip()) for hit in restored_hits)
            row['product_adapter'].update(
                restored_results=restored_hits,
                restored_nonempty_body=restored_nonempty,
                restored_matches_official_context=(len(restored_hits) == 1 and restored_nonempty
                                                    and restored_hits[0]['text'] == official_restored_context.strip()),
                restored_matches_official_layers=(len(restored_hits) == 1
                    and restored_hits[0].get('metadata', {}).get('layer_information') == official_restored_layers),
                reload_results_match=restored_hits == row['product_adapter']['results'],
                reload_official_context_matches=official_restored_context == row['product_adapter']['official_default_context'],
                reload_official_layers_match=official_restored_layers == row['product_adapter']['official_default_layers'])
        serialization = {'format': 'pickle', 'trusted_local_tree_only': True,
                         'bytes': tree_path.stat().st_size, 'sha256': sha256(tree_path),
                         'reload_all_queries_match': all(row['reload_matches'] for row in rows)}
    product_checks = ('nonempty_body', 'matches_official_context', 'matches_official_layers',
                      'restored_nonempty_body', 'restored_matches_official_context',
                      'restored_matches_official_layers', 'reload_results_match',
                      'reload_official_context_matches', 'reload_official_layers_match')
    product_verification = {
        'class': 'moyuan.graph_raptor.RaptorBackend',
        'module_path': adapter_path.relative_to(product_root).as_posix(),
        'module_sha256': sha256(adapter_path),
        'availability': product_backend.availability,
        'restored_availability': restored_backend.availability,
        'query_count': len(rows), 'search_calls': 2 * len(rows),
        'parameters': {'limit': 4, 'official_top_k': 4, 'official_question_argument': 'positional',
                       'official_other_arguments': 'defaults'},
        'all_checks_passed': all(row['product_adapter'][check] for row in rows for check in product_checks),
        'memory_service_exercised': False,
        'limits': [
            'The engine returns aggregated context with layer metadata; product normalization returns one evidence row, not four independently identified memories.',
            'Aggregated context is untrusted external evidence, not authoritative memory facts or an ACL/revision-validated memory result.',
            'This exercises the real product engine adapter and serialization roundtrip, not the complete trained MemoryService pipeline or a production deployment.',
        ],
    }
    packages = {}
    for name in ('torch', 'transformers', 'sentence-transformers', 'huggingface-hub',
                 'numpy', 'scikit-learn', 'umap-learn'):
        packages[name] = importlib.metadata.version(name)
    result = {
        'schema': 1, 'run_id': uuid.uuid4().hex, 'started_utc': started_utc,
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'passed' if serialization['reload_all_queries_match'] and product_verification['all_checks_passed'] else 'failed',
        'runtime': 'official RAPTOR ClusterTreeBuilder and TreeRetriever; extractive summary and QA',
        'product_adapter_exercised': True,
        'product_adapter_verification': product_verification,
        'repository': 'parthsarthi03/raptor',
        'repository_commit': subprocess.check_output(['git', '-C', str(args.raptor_root), 'rev-parse', 'HEAD'], text=True).strip(),
        'script_sha256': sha256(__file__), 'python': sys.version, 'packages': packages,
        'model': 'sentence-transformers/all-MiniLM-L6-v2', 'model_sha256': sha256(model_file),
        'model_bytes': model_file.stat().st_size, 'query_count': len(rows),
        'keyword_hit_rate_at_4': sum(row['keyword_present_in_collapsed_context'] for row in rows) / len(rows),
        'leaf_recall_at_4': sum(row['leaf_recall_at_4'] for row in rows) / len(rows),
        'metric_definitions': {
            'keyword_hit_rate_at_4': 'Fraction of queries whose expected keyword occurs in concatenated collapsed-tree top-4 context; not Recall.',
            'leaf_recall_at_4': 'Mean |retrieved leaf IDs intersect labeled relevant leaf IDs| / |labeled relevant leaf IDs|; start_layer=0, num_layers=1, collapse_tree=False, k=4.',
            'scope': 'Four hand-authored questions over eight source sentences; one labeled relevant leaf per query, resolved by the complete answer sentence span (not a keyword). No blind, cross-corpus or hierarchical summary quality claim.'},
        'build_seconds': round(build_seconds, 4),
        'tree': {'num_layers': ra.tree.num_layers, 'nodes': len(ra.tree.all_nodes),
                 'leaf_nodes': len(ra.tree.leaf_nodes)},
        'corpus_sentences': SENTENCES,
        'leaf_documents': {str(node.index): node.text for node in ra.tree.leaf_nodes.values()},
        'rows': rows, 'serialization': serialization,
        'external_model_api_used': False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('status', 'query_count', 'keyword_hit_rate_at_4', 'leaf_recall_at_4')}, ensure_ascii=False))
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
