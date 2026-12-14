"""GraphRAG and RAPTOR compatible retrieval backends.

Heavy GraphRAG/RAPTOR runtimes stay optional.  The HTTP adapters call a
deployment-specific service, while the local modes implement deterministic
entity-graph and multi-level extractive retrieval for offline demos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable, Mapping, Sequence

from .adapters.embedding import tokenize


class FrontierBackendError(RuntimeError):
    """Raised when a frontier retrieval backend cannot serve a request."""


def _validate_endpoint(endpoint: str) -> str:
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("endpoint must be an http(s) URL")
    if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("refusing plaintext remote frontier endpoint")
    return endpoint.rstrip("/")


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post_json(url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with _opener().open(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise FrontierBackendError("HTTP %s from %s: %s" %
                                   (exc.code, url.split("/", 3)[2], detail)) from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise FrontierBackendError("frontier backend request failed: %s" % exc) from exc


def _normalise_response(body: Any, source: str) -> list[dict[str, Any]]:
    """Normalize common GraphRAG/RAPTOR service response shapes."""
    if isinstance(body, str):
        rows = [{"id": source + "-answer", "text": body, "score": 1.0}]
    elif isinstance(body, tuple) and body:
        # RAPTOR's reference implementation commonly returns
        # ``(context, layer_information)``.  Keep the layer data in metadata
        # so callers can inspect which tree levels supplied the context.
        context, layer_info = body[0], body[1] if len(body) > 1 else None
        if isinstance(context, str):
            rows = [{"id": source + "-context", "text": context, "score": 1.0,
                     "metadata": {"layer_information": layer_info}}]
        else:
            rows = context
    elif isinstance(body, Mapping):
        rows = body.get("results", body.get("data", body.get("items", body.get("evidence"))))
        if rows is None and body.get("answer"):
            rows = [{"id": "answer", "text": body["answer"], "score": body.get("score", 0.0)}]
    else:
        rows = body
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise FrontierBackendError("frontier service returned no result list")
    out = []
    for index, row in enumerate(rows):
        if isinstance(row, str):
            row = {"text": row}
        if not isinstance(row, Mapping):
            continue
        text = row.get("text", row.get("content", row.get("snippet", row.get("summary", ""))))
        if not isinstance(text, str) or not text.strip():
            continue
        item = dict(row)
        item["id"] = str(row.get("id", row.get("document_id", "%s-%d" % (source, index))))
        item["text"] = text.strip()
        item["source"] = str(row.get("source", source))
        if isinstance(row.get("metadata"), Mapping):
            item["metadata"] = dict(row["metadata"])
        try:
            item["score"] = float(row.get("score", row.get("relevance", 0.0)) or 0.0)
        except (TypeError, ValueError):
            item["score"] = 0.0
        out.append(item)
    return out


def _term_score(query: str, text: str) -> float:
    q = Counter(tokenize(query))
    d = Counter(tokenize(text))
    if not q or not d:
        return 0.0
    overlap = sum(min(count, d[token]) for token, count in q.items())
    return overlap / max(1, sum(q.values()))


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[。！？.!?])\s*|\n+", text) if part.strip()]


@dataclass(frozen=True)
class GraphDocument:
    id: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class _GraphIndex:
    documents: dict[str, GraphDocument]
    entities: dict[str, set[str]]
    neighbours: dict[str, set[str]]
    entity_docs: dict[str, set[str]]


def _extract_entities(text: str) -> set[str]:
    """Extract stable entity candidates without requiring an NLP package."""
    entities: set[str] = set()
    entities.update(re.findall(r"[\u4e00-\u9fff]{2,12}", text))
    entities.update(re.findall(r"\b[A-Z][A-Za-z0-9_-]{1,30}\b", text))
    entities.update(re.findall(r"\b[a-z][a-z0-9_-]{2,30}\b", text))
    return {item.strip().lower() for item in entities if item.strip()}


class GraphRAGBackend:
    """GraphRAG-compatible backend with official CLI, HTTP, and local modes.

    ``cli_path`` invokes the official Microsoft GraphRAG command as
    ``graphrag query --root <workspace> --method <local|global> --query``.
    The CLI is used only when explicitly configured; ``availability`` reports
    whether the executable and workspace are present.  ``endpoint`` supports
    a GraphRAG-compatible HTTP gateway.  ``documents`` builds an offline
    entity/co-occurrence graph for tests and no-network demos.
    """

    name = "graph"

    def __init__(self, documents: Iterable[Mapping[str, Any]] | None = None, *,
                 endpoint: str | None = None, api_key: str | None = None,
                 timeout: float = 60, entity_extractor: Callable[[str], Iterable[str]] | None = None,
                 cli_path: str | None = None, workspace: str | None = None,
                 method: str = "local"):
        if not endpoint and not cli_path and documents is None:
            raise ValueError("GraphRAGBackend needs documents, endpoint, or cli_path")
        if method not in {"local", "global"}:
            raise ValueError("GraphRAG method must be local or global")
        self.endpoint = _validate_endpoint(endpoint) if endpoint else None
        self.api_key = api_key
        self.timeout = float(timeout)
        self.entity_extractor = entity_extractor or _extract_entities
        self.cli_path = cli_path
        self.workspace = workspace
        self.method = method
        self._index = self._build_index(documents or []) if documents is not None else None

    @property
    def availability(self) -> dict[str, Any]:
        import shutil
        if self.endpoint:
            return {"available": True, "mode": "http", "endpoint": self.endpoint}
        if self.cli_path:
            executable = shutil.which(self.cli_path) or (self.cli_path if __import__('os').path.exists(self.cli_path) else None)
            ok = bool(executable and self.workspace and __import__('os').path.isdir(self.workspace))
            return {"available": ok, "mode": "official-cli", "executable": executable,
                    "workspace": self.workspace, "method": self.method,
                    "reason": None if ok else "graphrag CLI or workspace is unavailable"}
        return {"available": self._index is not None, "mode": "local", "reason": None if self._index else "no documents"}

    def _build_index(self, documents: Iterable[Mapping[str, Any]]) -> _GraphIndex:
        docs: dict[str, GraphDocument] = {}
        entities: dict[str, set[str]] = {}
        entity_docs: dict[str, set[str]] = defaultdict(set)
        for index, raw in enumerate(documents):
            if isinstance(raw, GraphDocument):
                doc = raw
            else:
                text = raw.get("text", raw.get("content", "")) if isinstance(raw, Mapping) else ""
                if not isinstance(text, str) or not text.strip():
                    continue
                doc = GraphDocument(str(raw.get("id", "doc-%d" % index)), text.strip(),
                                    dict(raw.get("metadata") or {}))
            docs[doc.id] = doc
            found = set(self.entity_extractor(doc.text))
            entities[doc.id] = found
            for entity in found:
                entity_docs[entity].add(doc.id)
        neighbours: dict[str, set[str]] = defaultdict(set)
        for ids in entity_docs.values():
            for left in ids:
                neighbours[left].update(ids - {left})
        return _GraphIndex(docs, entities, neighbours, dict(entity_docs))

    def _remote(self, query: str, limit: int) -> list[dict[str, Any]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        body = _post_json(self.endpoint, {"query": query, "top_k": limit, "limit": limit,
                                           "method": self.method}, headers, self.timeout)
        return _normalise_response(body, "graph")

    def _official_cli(self, query: str, limit: int) -> list[dict[str, Any]]:
        import json as _json
        import subprocess
        # Official GraphRAG CLI syntax uses the query as a positional value:
        # ``graphrag query \"...\" --root <workspace> --method local``.
        command = [self.cli_path, "query", query, "--root", self.workspace, "--method", self.method]
        try:
            completed = subprocess.run(command, capture_output=True, text=True,
                                       timeout=self.timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise FrontierBackendError("GraphRAG CLI unavailable: %s" % exc) from exc
        if completed.returncode:
            raise FrontierBackendError("GraphRAG CLI exited %d: %s" %
                                       (completed.returncode, completed.stderr[-300:]))
        raw = completed.stdout.strip()
        try:
            body = _json.loads(raw)
        except ValueError:
            body = {"results": [{"id": "graphrag-cli", "text": raw, "score": 1.0}]}
        return _normalise_response(body, "graph-cli")[:limit]

    def search(self, query: str, *, limit: int = 10, round_no: int | None = None):
        if not isinstance(query, str) or not query.strip():
            return []
        limit = max(1, int(limit))
        if self.endpoint:
            return self._remote(query, limit)[:limit]
        if self.cli_path:
            return self._official_cli(query, limit)
        index = self._index
        assert index is not None
        query_entities = set(self.entity_extractor(query))
        seed_docs: set[str] = set()
        for entity in query_entities:
            seed_docs.update(index.entity_docs.get(entity, set()))
        expanded = set(seed_docs)
        for doc_id in tuple(seed_docs):
            expanded.update(index.neighbours.get(doc_id, set()))
        candidates = expanded or set(index.documents)
        rows = []
        for doc_id in candidates:
            doc = index.documents[doc_id]
            lexical = _term_score(query, doc.text)
            entities = index.entities.get(doc_id, set())
            graph_hits = len(query_entities & entities)
            neighbour_bonus = 0.12 if doc_id not in seed_docs and seed_docs else 0.0
            score = min(1.0, lexical * 0.55 + min(1.0, graph_hits / max(1, len(query_entities))) * 0.35 + neighbour_bonus)
            if score <= 0 and seed_docs:
                continue
            rows.append({"id": doc.id, "text": doc.text, "score": score, "source": "graph-local",
                         "metadata": {**doc.metadata, "entities": sorted(entities),
                                      "graph_seed": doc_id in seed_docs,
                                      "graph_neighbour": doc_id in expanded - seed_docs}})
        rows.sort(key=lambda row: (-row["score"], row["id"]))
        return rows[:limit]


@dataclass(frozen=True)
class RaptorNode:
    id: str
    text: str
    level: int
    children: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _sentences_summary(texts: Sequence[str], max_chars: int = 800) -> str:
    sentences: list[str] = []
    seen: set[str] = set()
    for text in texts:
        for sentence in _sentences(text):
            key = " ".join(sentence.lower().split())
            if key and key not in seen:
                seen.add(key)
                sentences.append(sentence)
    return " ".join(sentences)[:max_chars].rstrip()


class RaptorBackend:
    """RAPTOR-compatible recursive tree backend.

    ``engine`` may be a real ``RetrievalAugmentation``-like object exposing
    ``retrieve(query=..., top_k=...)``.  ``tree_path`` loads a persisted JSON
    tree exported by a RAPTOR build.  ``endpoint`` calls an HTTP service.
    With only ``documents``, a deterministic local multi-level tree is built;
    this mode is explicitly reported as ``local`` in :attr:`availability`.
    """

    name = "hierarchical"

    def __init__(self, documents: Iterable[Mapping[str, Any]] | None = None, *,
                 endpoint: str | None = None, api_key: str | None = None,
                 timeout: float = 60, branch_factor: int = 3,
                 summarizer: Callable[[Sequence[str], int], str] | None = None,
                 engine: Any | None = None, tree_path: str | None = None):
        if not endpoint and engine is None and not tree_path and documents is None:
            raise ValueError("RaptorBackend needs documents, endpoint, engine, or tree_path")
        if branch_factor < 2:
            raise ValueError("branch_factor must be at least 2")
        self.endpoint = _validate_endpoint(endpoint) if endpoint else None
        self.api_key = api_key
        self.timeout = float(timeout)
        self.branch_factor = int(branch_factor)
        self.summarizer = summarizer or (lambda texts, max_chars=800: _sentences_summary(texts, max_chars))
        self.engine = engine
        self.tree_path = tree_path
        self._nodes: dict[str, RaptorNode] = {}
        self._roots: list[str] = []
        if tree_path:
            self._load_tree(tree_path)
        elif engine is None and endpoint is None:
            self._build_tree(documents or [])

    @property
    def availability(self) -> dict[str, Any]:
        import os
        if self.engine is not None:
            return {"available": callable(getattr(self.engine, "retrieve", None)), "mode": "retrieval-augmentation-object",
                    "reason": None if callable(getattr(self.engine, "retrieve", None)) else "engine lacks retrieve"}
        if self.endpoint:
            return {"available": True, "mode": "http", "endpoint": self.endpoint}
        if self.tree_path:
            return {"available": bool(self._nodes), "mode": "tree-file", "tree_path": self.tree_path,
                    "reason": None if self._nodes else "tree file is missing or empty"}
        return {"available": bool(self._nodes), "mode": "local", "reason": None if self._nodes else "no documents"}

    def _load_tree(self, path: str):
        try:
            body = json.loads(__import__('pathlib').Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FrontierBackendError("cannot load RAPTOR tree: %s" % exc) from exc
        rows = body.get("nodes", body) if isinstance(body, Mapping) else body
        if not isinstance(rows, Sequence):
            raise FrontierBackendError("RAPTOR tree must contain a nodes list")
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                continue
            text = row.get("text", row.get("summary", row.get("content", "")))
            if not isinstance(text, str) or not text.strip():
                continue
            node = RaptorNode(str(row.get("id", "node-%d" % index)), text.strip(),
                              int(row.get("level", 0) or 0),
                              tuple(map(str, row.get("children", ()) or ())),
                              dict(row.get("metadata") or {}))
            self._nodes[node.id] = node
        referenced = {child for node in self._nodes.values() for child in node.children}
        self._roots = [node.id for node in self._nodes.values() if node.id not in referenced]

    def _build_tree(self, documents: Iterable[Mapping[str, Any]]):
        leaves: list[RaptorNode] = []
        for index, raw in enumerate(documents):
            text = raw.get("text", raw.get("content", "")) if isinstance(raw, Mapping) else ""
            if not isinstance(text, str) or not text.strip():
                continue
            node = RaptorNode(str(raw.get("id", "doc-%d" % index)), text.strip(), 0, (),
                              dict(raw.get("metadata") or {}))
            self._nodes[node.id] = node
            leaves.append(node)
        current = leaves
        level = 1
        while len(current) > self.branch_factor:
            groups: list[list[RaptorNode]] = [[] for _ in range(self.branch_factor)]
            current = sorted(current, key=lambda n: (-len(tokenize(n.text)), n.id))
            for index, node in enumerate(current):
                groups[index % self.branch_factor].append(node)
            parents: list[RaptorNode] = []
            for group_index, group in enumerate(groups):
                if not group:
                    continue
                child_ids = tuple(item.id for item in group)
                parent = RaptorNode("raptor-%d-%d" % (level, group_index),
                                    self.summarizer([item.text for item in group], 800), level,
                                    child_ids, {"children": list(child_ids), "level": level})
                self._nodes[parent.id] = parent
                parents.append(parent)
            current = parents
            level += 1
        self._roots = [node.id for node in current]

    def _remote(self, query: str, limit: int):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        body = _post_json(self.endpoint, {"query": query, "top_k": limit, "limit": limit}, headers, self.timeout)
        return _normalise_response(body, "raptor")

    def _engine_search(self, query: str, limit: int):
        retrieve = getattr(self.engine, "retrieve", None)
        if not callable(retrieve):
            raise FrontierBackendError("RAPTOR engine lacks retrieve()")
        try:
            result = retrieve(query=query, top_k=limit)
        except TypeError:
            try:
                result = retrieve(query, top_k=limit)
            except TypeError:
                result = retrieve(question=query, top_k=limit)
        return _normalise_response(result, "raptor-engine")[:limit]

    def search(self, query: str, *, limit: int = 10, round_no: int | None = None):
        if not isinstance(query, str) or not query.strip():
            return []
        limit = max(1, int(limit))
        if self.engine is not None:
            return self._engine_search(query, limit)
        if self.endpoint:
            return self._remote(query, limit)[:limit]
        qtokens = set(tokenize(query))
        rows = []
        for node in self._nodes.values():
            overlap = len(qtokens & set(tokenize(node.text)))
            if not overlap:
                continue
            lexical = overlap / max(1, len(qtokens))
            score = min(1.0, lexical * 0.85 + min(0.15, node.level * 0.05))
            rows.append({"id": node.id, "text": node.text, "score": score, "source": "raptor-local",
                         "metadata": {**node.metadata, "level": node.level, "children": list(node.children)}})
        rows.sort(key=lambda row: (-row["score"], -row["metadata"].get("level", 0), row["id"]))
        return rows[:limit]

