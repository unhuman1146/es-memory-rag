"""Explicit per-profile configuration; no ambient ~/.es-memory-rag fallback."""
import json
from pathlib import Path
from .curator import OpenAICompatibleCurator


def configured_service(path, config, secret, *, adaptive_backend_factory=None):
    from .service import MemoryService
    curator, factory = None, None
    if config.get('curator'):
        c = config['curator']
        key = secret(c.get('key_env', 'MOYUAN_CURATOR_API_KEY'))
        if not key:
            raise ValueError('curator key unavailable in current profile')
        curator = OpenAICompatibleCurator(c['base_url'], c['model'], key, timeout=15)
    rag = config.get('rag') or {}
    if rag.get('mode', 'local') not in ('local', 'hybrid', 'adaptive', 'mam-rag', 'learned'):
        raise ValueError('rag.mode must be local, hybrid, adaptive, mam-rag or learned')
    if rag.get('mode') == 'learned':
        from .learned_memory import LearnedMemoryFactory
        factory = LearnedMemoryFactory.from_config(rag.get('learned') or {})
    if rag.get('mode') in ('adaptive', 'mam-rag'):
        from .adaptive_memory import AdaptiveMemoryAdapter
        from .adaptive_retrieval import RetrievalBudget
        options = rag.get('adaptive') or {}
        if not isinstance(options, dict):
            raise ValueError('rag.adaptive must contain an object')
        # JSON cannot select Python imports or silently authorize external
        # disclosure. Real backends are supplied by the trusted host factory.
        allowed = {'max_rounds', 'max_candidates', 'max_evidence_chars', 'min_confidence', 'max_documents'}
        if set(options) - allowed:
            raise ValueError('unsupported rag.adaptive option')
        budget = RetrievalBudget(**{key: value for key, value in options.items() if key != 'max_documents'})
        maximum = options.get('max_documents', 1000)
        if type(maximum) is not int or not 1 <= maximum <= 10000:
            raise ValueError('rag.adaptive.max_documents must be an integer in 1..10000')
        def factory(engine):
            return AdaptiveMemoryAdapter(engine, budget=budget, max_documents=maximum,
                                         backend_factory=adaptive_backend_factory)
    if rag.get('mode') == 'hybrid':
        from .adapters.embedding import SiliconFlowEmbedding
        from .adapters.rerank import SiliconFlowReranker
        from .adapters.keyword_store import HybridSqliteStore
        from .adapters.hybrid import HybridRAGAdapter
        key = secret(rag.get('key_env', 'MOYUAN_RAG_API_KEY'))
        if not key:
            raise ValueError('RAG key unavailable in current profile')
        endpoint = rag.get('base_url', 'https://api.siliconflow.cn/v1')
        if not endpoint.startswith(('https://', 'http://127.0.0.1:', 'http://localhost:')):
            raise ValueError('RAG endpoint must use HTTPS or loopback')
        # Calibrated floor is explicitly required rather than silently invented.
        floor = rag['rerank_min_relevance']
        def factory(engine):
            embedding = SiliconFlowEmbedding(model=rag.get('embedding_model', 'BAAI/bge-m3'), api_key=key,
                                             base_url=endpoint, dim=int(rag.get('dim', 1024)), timeout=2)
            reranker = SiliconFlowReranker(model=rag.get('rerank_model', 'BAAI/bge-reranker-v2-m3'),
                                          api_key=key, base_url=endpoint, timeout=2)
            return HybridRAGAdapter(embedding, HybridSqliteStore(Path(path).with_suffix('.index.db')),
                                    engine=engine, reranker=reranker, rerank_min_relevance=floor)
    # Stock adapters store documents in the profile DB or its fixed sidecar.
    mode = rag.get('mode', 'local')
    backend = {'hybrid': 'builtin:hybrid', 'learned': 'builtin:learned',
               'mam-rag': 'builtin:adaptive', 'adaptive': 'builtin:adaptive'}.get(mode)
    if adaptive_backend_factory is not None and mode in ('adaptive', 'mam-rag'):
        backend = rag.get('erasure_backend_id')
    return MemoryService(path, curator=curator, adapter_factory=factory, erasure_backend_id=backend)


def read_config(home):
    path = Path(home) / 'moyuan.json'
    config = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if not isinstance(config, dict):
        raise ValueError('moyuan.json must contain an object')
    return config
