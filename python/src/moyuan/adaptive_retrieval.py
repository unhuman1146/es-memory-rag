"""Adaptive retrieval orchestration for the Moyuan memory stack.

This module is deliberately small and dependency-free.  It does not replace
the existing lexical or hybrid adapters; it chooses among them and optional
graph, hierarchical, iterative, and verifier backends.  A deployment can
wire Microsoft GraphRAG, RAPTOR, ColBERT, or a custom search service behind
the protocols without changing the host-facing memory API.

The controller treats retrieval as a bounded decision loop:

    classify -> retrieve -> deduplicate -> verify -> refine/stop

    The verifier is advisory.  It never grants authority, changes memory state,
    or bypasses the ACL and revision checks already enforced by the memory
    engine.  Evidence returned by an untrusted backend is reference material.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import hashlib
from itertools import islice
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence


class RetrievalError(RuntimeError):
    """Raised for invalid controller configuration or backend contracts."""


@dataclass(frozen=True)
class RetrievalBudget:
    """Hard limits shared by all stages of one retrieval request."""

    max_rounds: int = 3
    max_candidates: int = 24
    max_evidence_chars: int = 20_000
    min_confidence: float = 0.55

    def __post_init__(self):
        if type(self.max_rounds) is not int or not 1 <= self.max_rounds <= 8:
            raise ValueError('max_rounds must be an integer in 1..8')
        if type(self.max_candidates) is not int or not 1 <= self.max_candidates <= 500:
            raise ValueError('max_candidates must be an integer in 1..500')
        if type(self.max_evidence_chars) is not int or not 100 <= self.max_evidence_chars <= 2_000_000:
            raise ValueError('max_evidence_chars must be an integer in 100..2000000')
        if not math.isfinite(float(self.min_confidence)) or not 0 <= self.min_confidence <= 1:
            raise ValueError('min_confidence must be in 0..1')


@dataclass(frozen=True)
class RetrievalPlan:
    strategy: str
    query: str
    reason: str
    subqueries: tuple[str, ...] = ()


@dataclass(frozen=True)
class Evidence:
    """Normalized evidence item; metadata is retained for provenance/ACL."""

    id: str
    text: str
    score: float = 0.0
    source: str = ''
    metadata: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if not self.id or not isinstance(self.id, str):
            raise ValueError('evidence id must be a non-empty string')
        if not isinstance(self.text, str) or not self.text:
            raise ValueError('evidence text must be a non-empty string')
        if not math.isfinite(float(self.score)):
            raise ValueError('evidence score must be finite')


class RetrievalBackend(Protocol):
    """Minimum backend contract. Optional methods are detected dynamically."""

    def search(self, query: str, *, limit: int = 10) -> Sequence[Mapping[str, Any]]: ...


class RetrievalVerifier(Protocol):
    def verify(self, query: str, evidence: Sequence[Evidence]) -> Mapping[str, Any]: ...


class QueryRouter:
    """Deterministic first-pass router; a model can replace this later."""

    _graph = re.compile(r'(关系|关联|联系|相关|谁和谁|为什么.*有关|时间线|因果|节点|关系网|how are .* related|relationship)', re.I)
    _hierarchy = re.compile(r'(总结|概括|主题|整体|全文|报告|核心观点|主要趋势|归纳|summari[sz]e|main themes|overall)', re.I)
    _colbert = re.compile(r'(精确|逐字|原文|术语|代码|token|MaxSim|细粒度|exact|quoted|identifier)', re.I)
    _iterative = re.compile(r'(为什么|为何|如何|怎样|比较|区别|影响|步骤|以及|多跳|证据|why|how|compare|difference|impact)', re.I)

    def plan(self, query: str) -> RetrievalPlan:
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query must be a non-empty string')
        query = query.strip()
        if len(query) > 100_000:
            raise ValueError('query exceeds 100000 characters')
        if self._graph.search(query):
            return RetrievalPlan('graph', query, 'relationship or temporal language detected')
        if self._hierarchy.search(query) or len(query) > 300:
            return RetrievalPlan('hierarchical', query, 'global or long-context synthesis requested')
        if self._colbert.search(query):
            return RetrievalPlan('colbert', query, 'fine-grained or exact-match language detected')
        if self._iterative.search(query) or query.count('?') + query.count('？') > 1:
            return RetrievalPlan('iterative', query, 'multi-step or comparative question detected')
        return RetrievalPlan('hybrid', query, 'bounded default semantic+lexical retrieval')


def _normalise(item: Mapping[str, Any], index: int, source: str) -> Evidence:
    if not isinstance(item, Mapping):
        raise RetrievalError('backend returned a non-object candidate')
    text = item.get('text', item.get('content', item.get('body', '')))
    if not isinstance(text, str) or not text.strip():
        raise RetrievalError('backend candidate is missing text')
    identity = item.get('id', item.get('memory_id', item.get('key', '')))
    identity = str(identity or ('anonymous-' + hashlib.sha256((source + '\0' + text).encode()).hexdigest()))
    try:
        score = float(item.get('score', item.get('relevance', 0.0)) or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    metadata = dict(item.get('metadata') or {})
    for key in ('memory_id', 'revision', 'owner', 'scope', 'author', 'source_ids',
                'visibility', 'deleted_at', 'purged', 'profile', 'projection_hash'):
        if key in item:
            if key in metadata and metadata[key] != item[key]:
                raise RetrievalError('conflicting candidate provenance: ' + key)
            metadata[key] = item[key]
    return Evidence(identity, text.strip(), score, str(item.get('source', source) or source), metadata)


class AdaptiveRetrievalController:
    """Route and combine optional retrieval stages under one hard budget.

    ``backends`` may contain ``hybrid`` (required), plus ``local``, ``graph``,
    ``hierarchical``, ``iterative``, ``colbert`` and ``verifier``.  A backend can implement
    the minimum ``search`` method or a strategy-specific method named
    ``graph_search``, ``hierarchical_search`` or ``iterative_search``.
    """

    def __init__(self, backends: Mapping[str, Any], *, router: QueryRouter | None = None,
                 budget: RetrievalBudget | None = None,
                 evidence_filter: Callable[[Evidence], Evidence | None] | None = None):
        if not isinstance(backends, Mapping) or not backends:
            raise ValueError('at least one retrieval backend is required')
        if 'hybrid' not in backends and 'local' not in backends:
            raise ValueError('a hybrid or local fallback backend is required')
        self.backends = dict(backends)
        self.router = router or QueryRouter()
        self.budget = budget or RetrievalBudget()
        self.evidence_filter = evidence_filter

    def _filter(self, items):
        if self.evidence_filter is None:
            return list(items)
        accepted = []
        for item in items:
            checked = self.evidence_filter(item)
            if checked is not None:
                if not isinstance(checked, Evidence):
                    raise RetrievalError('evidence_filter must return Evidence or None')
                accepted.append(checked)
        return accepted

    def _resolve(self, strategy):
        if self.backends.get(strategy) is not None:
            return strategy, self.backends[strategy]
        fallback = 'hybrid' if self.backends.get('hybrid') is not None else 'local'
        return fallback, self.backends.get(fallback)

    def _backend(self, strategy: str):
        backend = self.backends.get(strategy)
        if backend is None:
            backend = self.backends.get('hybrid') or self.backends.get('local')
        return backend

    def _call(self, backend, strategy: str, query: str, limit: int, round_no: int):
        method = getattr(backend, strategy + '_search', None)
        if callable(method):
            return method(query, limit=limit, round_no=round_no)
        search = getattr(backend, 'search', None)
        if not callable(search):
            raise RetrievalError('backend does not implement search')
        return search(query, limit=limit)

    @staticmethod
    def _dedupe(items: Iterable[Evidence], limit: int, chars: int) -> list[Evidence]:
        chosen: dict[str, Evidence] = {}
        for item in items:
            prior = chosen.get(item.id)
            if prior is None or item.score > prior.score:
                chosen[item.id] = item
        ordered = sorted(chosen.values(), key=lambda x: (-x.score, x.id))
        out, used = [], 0
        for item in ordered:
            if len(out) >= limit:
                break
            if used + len(item.text) > chars:
                continue
            out.append(item)
            used += len(item.text)
        return out

    @staticmethod
    def _refine_query(query: str, evidence: Sequence[Evidence], round_no: int) -> str:
        # Deterministic fallback refinement. A model-backed backend can expose
        # ``refine_query`` for a better rewrite; never send the whole corpus.
        hints = []
        for item in evidence[:3]:
            words = re.findall(r'[\w\u4e00-\u9fff]{2,}', item.text)
            hints.extend(words[:4])
        suffix = ' '.join(dict.fromkeys(hints))
        return query if not suffix else query + ' ' + suffix

    def retrieve(self, query: str, *, limit: int | None = None,
                 require_verification: bool = False) -> dict[str, Any]:
        plan = self.router.plan(query)
        limit = self.budget.max_candidates if limit is None else limit
        if type(limit) is not int or not 1 <= limit <= self.budget.max_candidates:
            raise ValueError('limit must be in 1..budget.max_candidates')
        evidence: list[Evidence] = []
        trace: list[dict[str, Any]] = []
        current_query = plan.query
        confidence = 0.0
        verified = False
        stop_reason = 'budget'
        next_strategy = plan.strategy
        fallback = 'hybrid' if self.backends.get('hybrid') is not None else 'local'
        for round_no in range(1, self.budget.max_rounds + 1):
            requested = next_strategy
            strategy, backend = self._resolve(requested)
            if backend is None:
                stop_reason = 'no-backend'
                break
            try:
                raw = self._call(backend, strategy, current_query, limit, round_no)
                added = [_normalise(item, i, strategy) for i, item in enumerate(
                    islice(raw if raw is not None else (), self.budget.max_candidates * 4))]
                trace.append({'round': round_no, 'strategy': strategy, 'query': current_query,
                              'requested_strategy': requested, 'candidates': len(added)})
            except Exception as exc:
                trace.append({'round': round_no, 'strategy': strategy, 'query': current_query,
                              'error': type(exc).__name__})
                recovery = None
                if strategy not in ('hybrid', 'local'):
                    recovery = fallback
                elif strategy == 'hybrid' and self.backends.get('local') is not None and self.backends['local'] is not backend:
                    recovery = 'local'
                if recovery is not None and round_no < self.budget.max_rounds:
                    next_strategy = recovery
                    current_query = plan.query
                    continue
                stop_reason = 'backend-error'
                break

            try:
                evidence = self._dedupe(self._filter([*evidence, *added]), limit,
                                        self.budget.max_evidence_chars)
                trace[-1]['kept'] = len(evidence)
            except Exception as exc:
                trace[-1]['policy_error'] = type(exc).__name__
                evidence, confidence, verified = [], 0.0, False
                stop_reason = 'policy-error'
                break

            verifier = self.backends.get('verifier')
            if verifier is not None:
                try:
                    result = verifier.verify(plan.query, tuple(evidence))
                    if not isinstance(result, Mapping):
                        raise RetrievalError('verifier must return a mapping')
                    value = result.get('confidence', 0.0)
                    flag = result.get('verified', False)
                    if (isinstance(value, bool) or not isinstance(value, (float, int))
                            or not math.isfinite(value) or not 0 <= value <= 1
                            or type(flag) is not bool):
                        raise RetrievalError('invalid verifier confidence or verified flag')
                    confidence = float(value) if evidence else 0.0
                    verified = bool(evidence) and flag and confidence >= self.budget.min_confidence
                    trace[-1]['verification'] = {'confidence': confidence, 'verified': verified}
                    if verified:
                        stop_reason = 'verified'
                        break
                except Exception as exc:
                    trace[-1]['verification_error'] = type(exc).__name__
                    confidence, verified = 0.0, False
                    stop_reason = 'verification-error'
                    break
            elif require_verification:
                stop_reason = 'verification-unavailable'
                break
            elif evidence:
                confidence = max(0.0, min(1.0, evidence[0].score))
                if confidence >= self.budget.min_confidence:
                    stop_reason = 'retrieved'
                    break

            if round_no < self.budget.max_rounds:
                next_strategy = 'iterative'
                refiner = getattr(backend, 'refine_query', None)
                try:
                    checked = self._dedupe(self._filter(evidence), limit, self.budget.max_evidence_chars)
                    if checked != evidence:
                        confidence, verified = 0.0, False
                    evidence = checked
                except Exception as exc:
                    trace[-1]['policy_error'] = type(exc).__name__
                    evidence, confidence, verified = [], 0.0, False
                    stop_reason = 'policy-error'
                    break
                try:
                    current_query = (refiner(plan.query, tuple(evidence), round_no) if callable(refiner)
                                     else self._refine_query(plan.query, evidence, round_no))
                    if not isinstance(current_query, str) or not current_query.strip() or len(current_query) > 100_000:
                        raise RetrievalError('invalid refined query')
                except Exception as exc:
                    trace[-1]['refinement_error'] = type(exc).__name__
                    stop_reason = 'refinement-error'
                    break
        try:
            final = self._dedupe(self._filter(evidence), limit, self.budget.max_evidence_chars)
            if final != evidence:
                confidence, verified, stop_reason = 0.0, False, 'policy-changed'
            evidence = final
        except Exception:
            evidence, confidence, verified, stop_reason = [], 0.0, False, 'policy-error'
        if stop_reason == 'budget':
            stop_reason = 'insufficient-confidence' if evidence else 'empty'
        return {'plan': plan, 'evidence': evidence, 'confidence': confidence,
                'verified': verified, 'rounds': len(trace), 'stop_reason': stop_reason,
                'trace': trace}


class FunctionBackend:
    """Tiny adapter for existing ``search(query, limit)`` callables."""

    def __init__(self, function: Callable[..., Sequence[Mapping[str, Any]]], *, name='custom'):
        if not callable(function):
            raise TypeError('function backend must be callable')
        self.function, self.name = function, name

    def search(self, query: str, *, limit: int = 10):
        return self.function(query, limit=limit)

