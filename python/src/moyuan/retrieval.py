"""Offline lexical adapter plus a factory hook for the existing production RAG."""
from .adapters.embedding import tokenize
from .language import veto_blocks
import json
import math
from collections.abc import Mapping


def authorized_row(engine, owner, vetoes, proactive, now, memory_id, revision):
    """The authority gate shared by retrieval and all external processing stages."""
    if not owner or not isinstance(memory_id, str) or type(revision) is not int:
        return None
    row = engine.row(memory_id)
    if (not row or row['owner'] != owner or row['visibility'] != 'private'
            or row['deleted_at'] is not None or row['purged']
            or row['profile'] == 'archived' or revision != row['revision']):
        return None
    # Rewordings of a boundary ("父亲病情" vs "我爸住院了") are blocked too.
    if any((scope == 'all' or proactive) and veto_blocks(topic, row['text'])
           for topic, scope in vetoes.items()):
        return None
    if not engine.injection_allowed(memory_id, now=now, user_initiated=not proactive):
        return None
    return row


def hydrate_candidate(row, candidate):
    """Only authoritative text/provenance and finite ranking numbers cross a gate."""
    result = dict(memory_id=row['id'], revision=row['revision'], text=row['text'],
                  owner=row['owner'], weight=row['weight'],
                  source_ids=json.loads(row['source_ids'] or '[]'), created_at=row['created_at'])
    for field in ('score', 'relevance', 'rerank_score'):
        value = candidate.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            result[field] = value
    return result


class LocalLexicalAdapter:
    require_rerank = False

    def __init__(self, engine):
        self.engine = engine

    def search(self, query, acl_filter=None, limit=10):
        owner = (acl_filter or {}).get('requester', '')
        tokens = set(tokenize(query))
        if not tokens or not owner:
            return []
        # Scope restriction happens inside SQL, before scoring or external calls.
        rows = self.engine.db.execute("""SELECT id,revision,text,weight,source_ids FROM memories
            WHERE owner=? AND visibility='private' AND deleted_at IS NULL AND purged=0 AND profile!='archived'""", (owner,))
        # The tokenizer emits each unified ideograph individually. For a short
        # all-ideograph query, substring membership is the exact token test.
        short_cjk = len(tokens) <= 8 and all(len(t) == 1 and '\u4e00' <= t <= '\u9fff' for t in tokens)
        hits = []
        for row in rows:
            text = row['text']
            if short_cjk:
                overlap = sum(t in text for t in tokens)
            else:
                overlap = len(tokens.intersection(tokenize(text)))
            score = overlap / len(tokens)
            if not overlap or score < .15:
                continue
            hits.append(dict(memory_id=row['id'], revision=row['revision'], text=row['text'],
                             weight=row['weight'], relevance=score, score=score,
                             source_ids=row['source_ids']))
        hits.sort(key=lambda hit: (-hit['relevance'], hit['memory_id']))
        return hits[:limit] if limit else hits

    def rerank(self, query, candidates):
        return {'status': 'degraded', 'reason': 'local lexical retrieval; semantic reranker not configured',
                'candidates': candidates, 'reranker_backend': 'local-lexical'}


class ScopeAdapter:
    """Never let a configurable backend export another user's candidate to rerank."""
    def __init__(self, backend, engine, owner, vetoes, proactive, now=None):
        self.backend, self.engine, self.owner = backend, engine, owner
        self.vetoes, self.proactive = vetoes, proactive
        self.now = now
        self.require_rerank = getattr(backend, 'require_rerank', True)
        self.relevance_stage = getattr(backend, 'relevance_stage', None)
        self.rerank_min_relevance = getattr(backend, 'rerank_min_relevance', None)
        bind = getattr(backend, 'bind_context', None)
        if callable(bind):
            bind(owner=owner, vetoes=vetoes, proactive=proactive, now=now)

    def allowed(self, candidate):
        return self._hydrate(candidate) is not None

    def _hydrate(self, candidate):
        if not isinstance(candidate, Mapping):
            return None
        candidate = dict(candidate)
        row = authorized_row(self.engine, self.owner, self.vetoes, self.proactive,
                             self.now, candidate.get('memory_id'), candidate.get('revision'))
        return hydrate_candidate(row, candidate) if row else None

    def search(self, query, acl_filter=None, limit=10):
        return [safe for c in self.backend.search(query, {'requester': self.owner}, limit=limit)
                if (safe := self._hydrate(c)) is not None]

    def rerank(self, query, candidates):
        safe = [hydrated for c in candidates if (hydrated := self._hydrate(c)) is not None]
        allowed = {(c['memory_id'], c['revision']) for c in safe}
        result = self.backend.rerank(query, safe)
        if not isinstance(result, Mapping):
            return {'status': 'degraded', 'reason': 'unsupported rerank result', 'candidates': []}
        result = dict(result)
        # A reranker may reorder and score its input. It may not add memories
        # or bring back one that a boundary, deletion or revision removed, so
        # everything it returns passes the same gate again.
        candidates = result.get('candidates')
        if not isinstance(candidates, (list, tuple)):
            return {'status': 'degraded', 'reason': 'unsupported rerank candidates', 'candidates': []}
        checked = []
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            candidate = dict(candidate)
            hydrated = self._hydrate(candidate)
            if hydrated and (hydrated['memory_id'], hydrated['revision']) in allowed:
                checked.append(hydrated)
        return dict(result, candidates=checked)
