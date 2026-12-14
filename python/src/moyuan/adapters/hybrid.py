"""Independent dense/keyword recall, RRF candidate fusion, shared reranking."""
import math

from .rag_adapter import RAGAdapter


class HybridRAGAdapter(RAGAdapter):
    relevance_stage = 'rerank'

    def __init__(self, *args, rerank_min_relevance, rrf_k=60,
                 metadata_retrieval=None, metadata_limit=45, **kwargs):
        if (type(rerank_min_relevance) not in (float,int)
                or not math.isfinite(rerank_min_relevance) or not 0 <= rerank_min_relevance <= 1):
            raise ValueError('calibrated rerank_min_relevance in 0..1 is required')
        if type(rrf_k) is not int or rrf_k <= 0:
            raise ValueError('rrf_k must be a positive integer')
        if kwargs.get('require_rerank', True) is not True:
            raise ValueError('hybrid retrieval requires real reranking')
        kwargs['require_rerank'] = True
        super().__init__(*args, **kwargs)
        if not callable(getattr(self.store,'keyword_search',None)):
            raise ValueError('hybrid retrieval requires a keyword-capable store')
        self.rerank_min_relevance = float(rerank_min_relevance)
        self.rrf_k = rrf_k
        if type(metadata_limit) is not int or not 1 <= metadata_limit <= 256:
            raise ValueError('metadata_limit must be in 1..256')
        self.metadata_retrieval, self.metadata_limit = metadata_retrieval, metadata_limit

    def search_with_hints(self, query, hints, acl_filter=None, limit=10):
        """Add a bounded third branch without evicting the normal dual candidates.

        Unlike search(limit), this explicit method may return limit+metadata_limit.
        Every added item still goes through authority checks and true reranking.
        Missing metadata never narrows the independent semantic/keyword paths.
        """
        base = self.search(query, acl_filter, limit)
        if self.metadata_retrieval is None:
            raise ValueError('recall hints require an explicitly configured metadata directory')
        requester = (acl_filter or {}).get('requester') or (acl_filter or {}).get('owner')
        raw = self.metadata_retrieval.search(hints, limit=self.metadata_limit, acl_filter=acl_filter)
        extra = self._search_candidates(raw, requester, apply_relevance_floor=False)
        merged = {(c['memory_id'], c['revision']): dict(c) for c in base}
        for candidate in extra:
            key = (candidate['memory_id'], candidate['revision'])
            if key not in merged:
                merged[key] = dict(candidate, retrieval_sources=['metadata'])
            else:
                item = merged[key]
                item['retrieval_sources'] = list(item.get('retrieval_sources', [])) + ['metadata']
                if candidate['text'] != item['text']:
                    item['text'] += '\n' + candidate['text']
        # A directory lookup may have raced a correction/deletion during dual recall.
        checked = self._search_candidates(merged.values(), requester, apply_relevance_floor=False)
        positions = {key: i for i, key in enumerate(merged)}
        checked.sort(key=lambda c: positions[(c['memory_id'], c['revision'])])
        return checked

    def search(self, query, acl_filter=None, limit=10):
        if type(limit) is not int or limit < 0:
            raise ValueError('search limit must be nonnegative')
        if not isinstance(query,str) or not query.strip():
            return []
        # Preserve dense failure behavior: never disguise failed embeddings as
        # a successful dual retrieval. No cloud request is added by jieba.
        vector = super().search(query, acl_filter, limit)
        requester = (acl_filter or {}).get('requester') or (acl_filter or {}).get('owner')
        window = min(self.search_scan_limit,max(1,limit*3 if limit else self.search_scan_limit))
        previous = None
        while True:
            raw = self.store.keyword_search(query,limit=window,acl_filter=acl_filter)
            keyword = self._search_candidates(raw,requester,apply_relevance_floor=False)
            positions = {c['memory_id']:i for i,c in enumerate(raw)}
            keyword.sort(key=lambda c:positions[c['memory_id']])
            keys = tuple((c['memory_id'],c['revision']) for c in raw)
            if (limit and len(keyword)>=limit) or len(raw)<window or window>=self.search_scan_limit or keys==previous:
                break
            previous = keys
            window = min(self.search_scan_limit,window*2)
        keyword = keyword[:limit] if limit else keyword
        vector.sort(key=lambda c:c['relevance'],reverse=True)
        fused = {}
        for source, candidates in (('vector',vector),('keyword',keyword)):
            for rank,candidate in enumerate(candidates,1):
                key = (candidate['memory_id'],candidate['revision'])
                if key not in fused:
                    item = dict(candidate)
                    item.update(rrf_score=0.0,retrieval_sources=[])
                    fused[key] = item
                item = fused[key]
                item['rrf_score'] += 1.0/(self.rrf_k+rank)
                item['retrieval_sources'].append(source)
                if candidate['text'] != item['text']:
                    # The two branches can hit different chunks of one memory.
                    # Preserve both matching excerpts for the single rerank.
                    item['text'] += '\n' + candidate['text']
                if source=='vector':item['vector_relevance']=candidate['relevance']
                if source=='keyword':item['bm25_score']=candidate['bm25_score']
        # Recheck authority: one branch may have raced a correction/deletion.
        checked = self._search_candidates(fused.values(),requester,apply_relevance_floor=False)
        checked.sort(key=lambda c:(-c['rrf_score'],c['memory_id']))
        return checked[:limit] if limit else checked
