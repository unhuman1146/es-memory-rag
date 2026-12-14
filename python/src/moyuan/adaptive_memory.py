"""Authority-preserving MAM-RAG bridge for MemoryService and its outbox.

The durable index is a local SQLite projection, not a remote model index.
Graph/tree/hash-MaxSim are reference algorithms over a per-request authorized
snapshot. A trusted host may supply real backends; their output supplies ranks,
never new facts. Every result must name a current memory ID and revision.
"""
from __future__ import annotations

from collections.abc import Mapping

from .adaptive_retrieval import AdaptiveRetrievalController, Evidence, RetrievalBudget
from .adapters.embedding import tokenize
from .retrieval import authorized_row, hydrate_candidate


class _LexicalSnapshot:
    def __init__(self, documents):
        self.documents = documents

    def search(self, query, *, limit=10):
        tokens = set(tokenize(query))
        results = []
        for document in self.documents:
            overlap = tokens & set(tokenize(document['text']))
            if overlap:
                results.append({**document, 'score': len(overlap) / max(1, len(tokens))})
        return sorted(results, key=lambda item: (-item['score'], item['id']))[:limit]


class _HierarchyLeaves:
    """Use summary nodes for ranking, but return only their original fact leaves."""
    def __init__(self, documents):
        from .graph_raptor import RaptorBackend
        self.backend = RaptorBackend(documents)
        self.documents = {item['id']: item for item in documents}

    def search(self, query, *, limit=10):
        selected = {}
        for result in self.backend.search(query, limit=limit):
            pending = [result['id']]
            while pending:
                identity = pending.pop()
                if identity in self.documents:
                    prior = selected.get(identity)
                    if prior is None or result['score'] > prior['score']:
                        selected[identity] = {**self.documents[identity], 'score': result['score']}
                else:
                    node = self.backend._nodes.get(identity)
                    if node:
                        pending.extend(node.children)
        return sorted(selected.values(), key=lambda item: (-item['score'], item['id']))[:limit]


class AdaptiveMemoryAdapter:
    """Implement search/rerank/upsert/delete/close for the production service.

    ``backend_factory(documents)`` runs only after ACL, revision and sensitive
    gates, and may return named backends (including ``verifier``/``reranker``).
    The supplied documents contain authoritative provenance. External result
    metadata must preserve memory_id and revision. Bare generated answers are
    rejected. The caller owns remote index lifecycle; outbox acknowledgements
    confirm only this adapter's local durable projection index.
    """
    require_rerank = False
    mode = 'adaptive-reference'

    def __init__(self, engine, *, controller=None, backend_factory=None, budget=None,
                 max_documents=1000, router=None, reference_backends=True):
        if controller is not None and not isinstance(controller, AdaptiveRetrievalController):
            raise TypeError('controller must be AdaptiveRetrievalController')
        if backend_factory is not None and not callable(backend_factory):
            raise TypeError('backend_factory must be callable')
        if type(max_documents) is not int or not 1 <= max_documents <= 10000:
            raise ValueError('max_documents must be an integer in 1..10000')
        self.engine, self.template = engine, controller
        self.backend_factory, self.max_documents = backend_factory, max_documents
        self.budget = budget or (controller.budget if controller else RetrievalBudget())
        self.router = router or (controller.router if controller else None)
        self.reference_backends = reference_backends
        self.owner, self.vetoes, self.proactive, self.now = '', {}, True, None
        self.last_result, self._reranker = None, None
        self._owned_backends = []
        self._closed = False
        self._initialize_index()

    def _initialize_index(self):
        db = self.engine.db
        with db:
            db.execute('''CREATE TABLE IF NOT EXISTS my_adaptive_documents(
                memory_id TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                owner TEXT NOT NULL, text TEXT NOT NULL, source_ids TEXT NOT NULL)''')
            db.execute('CREATE INDEX IF NOT EXISTS my_adaptive_owner ON my_adaptive_documents(owner)')
            # Reconcile writes acknowledged while another retrieval mode was
            # active. Pending/failed events are deliberately left to sync_once;
            # this must never turn a failed index write into a fake success.
            db.execute('''DELETE FROM my_adaptive_documents WHERE
                NOT EXISTS (SELECT 1 FROM memories m WHERE m.id=memory_id
                    AND m.visibility='private' AND m.deleted_at IS NULL
                    AND m.purged=0 AND m.profile!='archived')
                AND NOT EXISTS (SELECT 1 FROM outbox o
                    WHERE o.memory_id=my_adaptive_documents.memory_id AND o.ack=0)''')
            db.execute('''INSERT INTO my_adaptive_documents
                SELECT m.id,m.revision,m.owner,m.text,m.source_ids FROM memories m
                WHERE m.visibility='private' AND m.deleted_at IS NULL AND m.purged=0
                AND m.profile!='archived'
                AND NOT EXISTS (SELECT 1 FROM outbox o WHERE o.memory_id=m.id AND o.ack=0)
                AND NOT EXISTS (SELECT 1 FROM my_adaptive_documents i
                    WHERE i.memory_id=m.id AND i.revision=m.revision AND i.owner=m.owner)
                ON CONFLICT(memory_id) DO UPDATE SET revision=excluded.revision,
                owner=excluded.owner,text=excluded.text,source_ids=excluded.source_ids''')

    def upsert(self, memory_id, revision, text, metadata):
        if self._closed:
            raise RuntimeError('adapter is closed')
        row = self.engine.row(memory_id)
        if not row or type(revision) is not int or row['revision'] != revision:
            raise ValueError('index upsert requires the current authoritative revision')
        if row['deleted_at'] is not None or row['purged'] or row['profile'] == 'archived':
            return self.delete(memory_id)
        # Never trust text/owner/provenance passed by an external backend.
        with self.engine.db:
            self.engine.db.execute('''INSERT INTO my_adaptive_documents VALUES(?,?,?,?,?)
                ON CONFLICT(memory_id) DO UPDATE SET revision=excluded.revision,
                owner=excluded.owner,text=excluded.text,source_ids=excluded.source_ids''',
                (memory_id, revision, row['owner'], row['text'], row['source_ids']))
        return {'ok': True, 'chunks': 1, 'target': 'local-adaptive-projection'}

    def delete(self, memory_id):
        if self._closed:
            raise RuntimeError('adapter is closed')
        with self.engine.db:
            self.engine.db.execute('DELETE FROM my_adaptive_documents WHERE memory_id=?', (memory_id,))
        return {'ok': True, 'target': 'local-adaptive-projection'}

    def bind_context(self, *, owner, vetoes, proactive, now=None):
        if self.owner and self.owner != owner:
            raise ValueError('adaptive adapter cannot be rebound across identities')
        self.owner, self.vetoes = owner, dict(vetoes)
        self.proactive, self.now = bool(proactive), now

    def _row(self, memory_id, revision):
        return authorized_row(self.engine, self.owner, self.vetoes, self.proactive,
                              self.now, memory_id, revision)

    def _filter(self, evidence):
        metadata = evidence.metadata
        memory_id = metadata.get('memory_id', evidence.id)
        revision = metadata.get('revision')
        row = self._row(memory_id, revision)
        if row is None:
            return None
        clean = hydrate_candidate(row, {'score': evidence.score})
        # Drop all untrusted metadata before verifier/refiner receives it.
        return Evidence(row['id'], row['text'], clean.get('score', 0.0),
                        'authoritative-memory', {key: value for key, value in clean.items()
                                                 if key not in ('text', 'score')})

    def _policy(self, evidence):
        safe = self._filter(evidence)
        host_filter = getattr(self.template, 'evidence_filter', None)
        if safe is not None and host_filter is not None:
            safe = host_filter(safe)
            if safe is not None:
                if not isinstance(safe, Evidence):
                    raise TypeError('host evidence_filter must return Evidence or None')
                safe = self._filter(safe)
        return safe

    def _documents(self):
        documents = []
        rows = self.engine.db.execute('''SELECT i.memory_id,i.revision FROM my_adaptive_documents i
            JOIN memories m ON m.id=i.memory_id AND m.revision=i.revision
            WHERE i.owner=? AND m.owner=? AND m.visibility='private'
            AND m.deleted_at IS NULL AND m.purged=0 AND m.profile!='archived'
            ORDER BY m.weight DESC,m.id''', (self.owner, self.owner))
        for row in rows:
            live = self._row(row['memory_id'], row['revision'])
            if live is None:
                continue
            clean = hydrate_candidate(live, {})
            documents.append({'id': live['id'], 'text': live['text'],
                              'metadata': {key: value for key, value in clean.items() if key != 'text'}})
            if len(documents) >= self.max_documents:
                break
        return documents

    def _reference_backends(self, documents):
        from .graph_raptor import GraphRAGBackend
        from .adapters.colbert import ColBERTBackend, HashingTokenEncoder
        lexical = _LexicalSnapshot(documents)
        if not self.reference_backends:
            return {'local': lexical}
        return {'local': lexical, 'hybrid': lexical, 'iterative': lexical,
                'graph': GraphRAGBackend(documents), 'hierarchical': _HierarchyLeaves(documents),
                'colbert': ColBERTBackend(HashingTokenEncoder(), documents)}

    def search(self, query, acl_filter=None, limit=10):
        if self._closed:
            raise RuntimeError('adapter is closed')
        if not self.owner or (acl_filter or {}).get('requester') != self.owner:
            return []
        documents = self._documents()
        backends = self._reference_backends(documents)
        if self.template:
            backends.update(self.template.backends)
        if self.backend_factory:
            supplied = self.backend_factory(documents)
            if not isinstance(supplied, Mapping):
                raise TypeError('backend_factory must return a backend mapping')
            backends.update(supplied)
            self._owned_backends.extend(supplied.values())
        self._reranker = backends.pop('reranker', None)
        controller = AdaptiveRetrievalController(backends, budget=self.budget,
            router=self.router, evidence_filter=self._policy)
        self.last_result = controller.retrieve(query, limit=min(limit or self.budget.max_candidates,
                                                               self.budget.max_candidates))
        candidates = []
        for item in self.last_result['evidence']:
            row = self._row(item.id, item.metadata.get('revision'))
            if row:
                candidates.append(hydrate_candidate(row, {'score': item.score,
                    'relevance': max(0.0, min(1.0, item.score))}))
        return candidates

    def rerank(self, query, candidates):
        safe = []
        for candidate in candidates:
            row = self._row(candidate.get('memory_id'), candidate.get('revision'))
            if row:
                safe.append(hydrate_candidate(row, candidate))
        if self._reranker is not None:
            outcome = self._reranker.rerank(query, safe)
            if not isinstance(outcome, dict):
                raise TypeError('reranker must return a status object')
            permitted = {(item['memory_id'], item['revision']) for item in safe}
            clean = []
            for item in outcome.get('candidates', []):
                if not isinstance(item, dict) or (item.get('memory_id'), item.get('revision')) not in permitted:
                    continue
                row = self._row(item['memory_id'], item['revision'])
                if row:
                    clean.append(hydrate_candidate(row, item))
            return {**outcome, 'candidates': clean}
        return {'status': 'degraded', 'reason': 'adaptive reference retrieval; no trained reranker configured',
                'candidates': safe, 'reranker_backend': 'adaptive-reference'}

    def close(self):
        if self._closed:
            return
        self._closed = True
        seen = set()
        for backend in self._owned_backends:
            if id(backend) not in seen:
                seen.add(id(backend))
                close = getattr(backend, 'close', None)
                if callable(close):
                    close()
        self._owned_backends.clear()
