"""Optional evidence join and bounded neural routing for Moyuan 2.4.7."""
from collections import defaultdict
import re

from moyuan.adaptive_experts import ExpertPolicy, query_regime
from moyuan.adaptive_memory import AdaptiveMemoryAdapter
from moyuan.adaptive_retrieval import RetrievalBudget
from moyuan.learned_memory import LearnedMemoryFactory, _LearnedEntryRouter, _LearnedMemoryAdapter
from moyuan.retrieval import hydrate_candidate
from moyuan.version import __version__
from moyuan_kag_preview import QUESTION, EN_QUESTION, LEAD, EN_LEAD, CITY, EN_CITY, statements, unique_link

CLOCK = re.compile(r"^[（(](?:提问时间|Question time)\s*[:：]\s*\d{4}-\d{2}-\d{2}[）)]\s*", re.I)
WIDE = {'probe24_fused','probe32_fused','probe32_raw'}

def project_from_query(query):
    if not isinstance(query,str) or len(query)>240:
        return None
    clean = CLOCK.sub('',query.strip())
    match = QUESTION.fullmatch(clean) or EN_QUESTION.fullmatch(clean)
    return match['project'].casefold() if match else None

def evidence_chain(project, documents):
    leads, cities = [], defaultdict(list)
    for doc in documents:
        if not doc.get('metadata',{}).get('source_ids'):
            continue
        for claim in statements(doc):
            lead = LEAD.fullmatch(claim) or EN_LEAD.fullmatch(claim)
            if lead and lead[1].casefold() == project:
                leads.append((lead[3].casefold(),lead[2].casefold() in {'是','is'},doc))
            city = CITY.fullmatch(claim) or EN_CITY.fullmatch(claim)
            if city:
                cities[city[1].casefold()].append((city[3].casefold(),city[2].casefold() in {'在','works in'},doc))
    lead = unique_link(leads)
    city = unique_link(cities[lead[0]]) if lead else None
    if not city:
        return []
    return list({doc['id']:doc for doc in (lead[1],city[1])}.values())

class EnglishBudgetPolicy(ExpertPolicy):
    """An optional experiment: bound both stages when the original policy selects a wide route."""
    @staticmethod
    def bounded(row,route):
        if route in WIDE and query_regime(row).startswith('en_'):
            return 'probe16_raw'
        return route

    def before_probe(self,row):
        return self.bounded(row,super().before_probe(row))

    def after_probe(self,row,scores):
        return self.bounded(row,super().after_probe(row,scores))

class KagLearnedAdapter(_LearnedMemoryAdapter):
    used_proof = False

    def search(self,query,acl_filter=None,limit=10):
        self.used_proof = False
        project = project_from_query(query)
        if project is None:
            return super().search(query,acl_filter,limit)
        if self._closed:
            raise RuntimeError('adapter is closed')
        if not self.owner or (acl_filter or {}).get('requester') != self.owner or type(limit) is not int or limit < 2:
            return []
        self.used_proof = True
        self.last_result = None
        self._reranker = None
        pending = self.engine.db.execute('SELECT 1 FROM outbox o JOIN memories m ON m.id=o.memory_id WHERE m.owner=? AND o.ack=0 LIMIT 1',(self.owner,)).fetchone()
        if pending:
            return []
        docs = self._documents()
        if len(docs) >= self.max_documents:
            return []
        candidates = []
        for doc in evidence_chain(project,docs):
            row = self._row(doc['id'],doc['metadata']['revision'])
            if row is None:
                return []
            candidates.append(hydrate_candidate(row,{'score':1.0,'relevance':1.0}))
        if sum(len(c['text']) for c in candidates)>self.budget.max_evidence_chars:
            return []
        return candidates

    def rerank(self,query,candidates):
        if not self.used_proof:
            return super().rerank(query,candidates)
        result = AdaptiveMemoryAdapter.rerank(self,query,candidates)
        if len(result['candidates'])!=len(candidates):
            result['candidates']=[]
        result.update(status='ok',reason='source-linked exact relations',reranker_backend='local-evidence-chain')
        return result

class KagLearnedFactory(LearnedMemoryFactory):
    """Use from_config just like LearnedMemoryFactory; immutable parent models and erasure lifecycle."""
    def __call__(self,engine):
        if __version__ != '2.4.7':
            raise ValueError('Requires tested Moyuan 2.4.7')
        return KagLearnedAdapter(engine,backend_factory=self._backends,max_documents=self.max_documents,
                router=_LearnedEntryRouter(),reference_backends=False,
                budget=RetrievalBudget(max_rounds=2,max_candidates=32,min_confidence=0))

    def enable_english_cap(self):
        """Opt in on a fresh factory, before building any authorized snapshot."""
        with self._lock:
            if self.experts is None or self.cache_misses:
                raise ValueError('Requires a fresh expert factory with a frozen policy')
            self.experts = EnglishBudgetPolicy(self.experts.config)

