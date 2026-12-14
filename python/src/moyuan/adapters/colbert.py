"""Late-interaction retrieval backends.

The production path uses a token encoder and ColBERT-style MaxSim scoring:
each query token selects its best matching document token and the per-token
scores are averaged.  The encoder is deliberately a separate dependency from
the index, so a deployment can use a Hugging Face model, a local service, or a
small deterministic encoder for offline demonstrations.

``TransformersColBERTEncoder`` is lazy and optional.  Importing Moyuan never
imports torch or transformers.  ``HashingTokenEncoder`` is deterministic and
dependency-free; it is useful for tests and demonstrations, but it is not a
semantic model and must not be presented as a quality benchmark for a trained
ColBERT checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from urllib.parse import urlencode, urlsplit
from typing import Any, Iterable, Mapping, Protocol, Sequence

from .embedding import tokenize


class ColBERTError(RuntimeError):
    """Raised when a late-interaction backend cannot serve a request."""


TokenMatrix = list[list[float]]


def _result_list(payload: Any, backend: str) -> Sequence[Any]:
    if isinstance(payload, Mapping):
        if payload.get('error'):
            raise ColBERTError('%s returned an error response' % backend)
        for key in ('topk', 'results', 'hits', 'data'):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise ColBERTError('%s returned an unsupported result shape' % backend)
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)):
        raise ColBERTError('%s returned an invalid result payload' % backend)
    return payload


def _score(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ColBERTError('ColBERT hit has an invalid score') from exc
    if not math.isfinite(result):
        raise ColBERTError('ColBERT hit has a non-finite score')
    return result


def _hit_metadata(item: Mapping[str, Any]) -> dict[str, Any]:
    metadata = item.get('metadata')
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ColBERTError('ColBERT hit metadata must be an object')
    result = dict(metadata or {})
    for key in ('rank', 'prob'):
        if key in item:
            result[key] = item[key]
    for key in ('memory_id', 'revision', 'owner', 'scope', 'author', 'source_ids',
                'visibility', 'deleted_at', 'purged', 'profile', 'projection_hash'):
        if key in item:
            if key in result and result[key] != item[key]:
                raise ColBERTError('conflicting ColBERT hit provenance: ' + key)
            result[key] = item[key]
    return result


class TokenEncoder(Protocol):
    """Encoder contract: one token-vector matrix per input text."""

    def encode(self, texts: Sequence[str]) -> list[TokenMatrix]: ...


def _normalise(vector: Sequence[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        return [0.0 for _ in values]
    return [value / norm for value in values]


def maxsim(query_tokens: Sequence[Sequence[float]], document_tokens: Sequence[Sequence[float]]) -> float:
    """Return mean ColBERT MaxSim over query tokens.

    Inputs are expected to be L2-normalized token vectors.  The implementation
    is pure Python so it remains usable in a dependency-free test environment;
    trained deployments can supply matrices produced by torch/transformers.
    """
    if not query_tokens or not document_tokens:
        return 0.0
    width = len(query_tokens[0])
    if width == 0 or any(len(row) != width for row in query_tokens):
        raise ColBERTError('query token vectors have inconsistent dimensions')
    if any(len(row) != width for row in document_tokens):
        raise ColBERTError('document token vectors have inconsistent dimensions')
    total = 0.0
    for query in query_tokens:
        total += max(sum(float(a) * float(b) for a, b in zip(query, doc))
                     for doc in document_tokens)
    return total / len(query_tokens)


class HashingTokenEncoder:
    """Deterministic token-level encoder for offline demos and unit tests.

    This preserves the late-interaction mechanics without downloading model
    weights.  Exact token overlap receives a high score; semantic similarity
    requires a trained encoder such as ``colbert-ir/colbertv2.0``.
    """

    backend = 'hashing-colbert'

    def __init__(self, dim: int = 64):
        if type(dim) is not int or not 4 <= dim <= 4096:
            raise ValueError('dim must be an integer in 4..4096')
        self.dim = dim

    @staticmethod
    def _token_vector(token: str, dim: int) -> list[float]:
        digest = hashlib.sha256(token.encode('utf-8')).digest()
        # Four signed bytes per slot gives a stable, compact sparse-ish vector.
        values = [0.0] * dim
        for index in range(0, len(digest), 2):
            slot = int.from_bytes(digest[index:index + 2], 'big') % dim
            values[slot] += 1.0 if digest[index] & 1 else -1.0
        return _normalise(values)

    def encode(self, texts: Sequence[str]) -> list[TokenMatrix]:
        return [[self._token_vector(token, self.dim) for token in tokenize(text)]
                for text in texts]


class TransformersColBERTEncoder:
    """Lazy official ColBERT encoder, including the trained linear projection.

    Queries and documents use the official, distinct tokenization and masking
    paths.  ``encode`` remains a document-encoding alias for compatibility.
    The encoding-only Checkpoint initializer needs no compiled scoring kernels.
    """

    backend = 'transformers-colbert'

    def __init__(self, model_name: str = 'colbert-ir/colbertv2.0', *,
                 max_length: int = 512, device: str | None = None,
                 query_max_length: int = 32, batch_size: int = 32,
                 trust_remote_code: bool = False, checkpoint: Any = None):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError('model_name must be a non-empty string')
        if type(max_length) is not int or not 4 <= max_length <= 512:
            raise ValueError('max_length must be an integer in 4..512')
        if type(query_max_length) is not int or not 4 <= query_max_length <= 512:
            raise ValueError('query_max_length must be an integer in 4..512')
        if type(batch_size) is not int or not 1 <= batch_size <= 1024:
            raise ValueError('batch_size must be an integer in 1..1024')
        self.model_name = model_name
        self.max_length = max_length
        self.query_max_length = query_max_length
        self.batch_size = batch_size
        self.device = device or os.environ.get('COLBERT_DEVICE') or 'cpu'
        self.trust_remote_code = bool(trust_remote_code)
        self._checkpoint = checkpoint

    def _load(self):
        if self._checkpoint is not None:
            return self._checkpoint
        try:
            import torch
            import string
            from transformers import AutoConfig, AutoTokenizer
            from colbert.infra import ColBERTConfig
            from colbert.modeling.checkpoint import Checkpoint
            from colbert.modeling.hf_colbert import class_factory
            from colbert.modeling.tokenization import QueryTokenizer, DocTokenizer
            from colbert.utils.amp import MixedPrecisionManager
        except ImportError as exc:
            raise ColBERTError(
                'TransformersColBERTEncoder requires optional dependencies '
                '"torch", "transformers" and "colbert-ai"; install moyuan-memory[colbert]') from exc
        try:
            # Official class_factory enables remote code internally. Inspect the
            # config first so the public trust_remote_code opt-in is respected.
            hf_config = AutoConfig.from_pretrained(
                self.model_name, trust_remote_code=self.trust_remote_code)
            if getattr(hf_config, 'auto_map', None) and not self.trust_remote_code:
                raise ColBERTError('custom ColBERT models require trust_remote_code=True')
            device = torch.device(self.device)
            if device.type not in ('cpu', 'cuda'):
                raise ColBERTError('ColBERT supports cpu and cuda devices')
            config = ColBERTConfig(checkpoint=self.model_name, doc_maxlen=self.max_length,
                                   query_maxlen=self.query_max_length)

            class EncodingCheckpoint(Checkpoint):
                """colbert-ai 0.2.22 encoding initialization without C++ scoring.

                query/doc and queryFromText/docFromText are inherited unchanged.
                Loading with output_loading_info also prevents a generic BERT
                checkpoint from silently creating a random projection layer.
                """
                def __init__(inner):
                    torch.nn.Module.__init__(inner)
                    inner.colbert_config = ColBERTConfig.from_existing(
                        ColBERTConfig.load_from_checkpoint(self.model_name), config)
                    inner.name = inner.colbert_config.model_name or self.model_name
                    if inner.name != self.model_name and not self.trust_remote_code:
                        base_config = AutoConfig.from_pretrained(inner.name, trust_remote_code=False)
                        if getattr(base_config, 'auto_map', None):
                            raise ColBERTError('custom ColBERT models require trust_remote_code=True')
                    model_class = class_factory(inner.name)
                    # The official wrapper omits Transformers' loading-info
                    # option; call its inherited loader with the same HF class.
                    inner.model, loading = super(model_class, model_class).from_pretrained(
                        self.model_name, colbert_config=inner.colbert_config,
                        output_loading_info=True)
                    if any(key.endswith('linear.weight') for key in loading['missing_keys']):
                        raise ColBERTError('checkpoint is missing the trained ColBERT linear projection')
                    inner.model.to(device)
                    inner.raw_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                    inner.eval()
                    inner.use_gpu = device.type == 'cuda'
                    inner.skiplist = {}
                    if inner.colbert_config.mask_punctuation:
                        inner.skiplist = {
                            token: True for symbol in string.punctuation
                            for token in (symbol, inner.raw_tokenizer.encode(
                                symbol, add_special_tokens=False)[0])}
                    inner.pad_token = inner.raw_tokenizer.pad_token_id
                    inner.verbose = 0
                    inner.query_tokenizer = QueryTokenizer(inner.colbert_config, verbose=0)
                    inner.doc_tokenizer = DocTokenizer(inner.colbert_config)
                    inner.amp_manager = MixedPrecisionManager(inner.use_gpu)

            self._checkpoint = EncodingCheckpoint()
        except ColBERTError:
            raise
        except Exception as exc:
            raise ColBERTError('failed to load ColBERT checkpoint %s: %s' %
                               (self.model_name, type(exc).__name__)) from exc
        return self._checkpoint

    def _encode(self, texts: Sequence[str], *, query: bool) -> list[TokenMatrix]:
        texts = list(texts)
        if not texts:
            return []
        if any(not isinstance(text, str) for text in texts):
            raise TypeError('texts must contain strings')
        checkpoint = self._load()
        try:
            rows = []
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                if query:
                    encoded = checkpoint.queryFromText(batch, to_cpu=True)
                else:
                    # keep_dims=False already returns CPU tensors in 0.2.22;
                    # to_cpu=True hits upstream's list.cpu() bug.
                    encoded = checkpoint.docFromText(batch, keep_dims=False, to_cpu=False)
                if len(encoded) != len(batch):
                    raise ColBERTError('encoder returned an unexpected batch size')
                rows.extend(row.detach().cpu().tolist() for row in encoded)
            return rows
        except ColBERTError:
            raise
        except Exception as exc:
            raise ColBERTError('ColBERT encoding failed: %s' % type(exc).__name__) from exc

    def encode_queries(self, texts: Sequence[str]) -> list[TokenMatrix]:
        return self._encode(texts, query=True)

    def encode_documents(self, texts: Sequence[str]) -> list[TokenMatrix]:
        return self._encode(texts, query=False)

    def encode(self, texts: Sequence[str]) -> list[TokenMatrix]:
        return self.encode_documents(texts)


@dataclass
class _Document:
    id: str
    text: str
    tokens: TokenMatrix
    source: str
    metadata: dict[str, Any]


class ColBERTBackend:
    """In-memory late-interaction backend implementing ``search(query, limit)``."""

    name = 'colbert'

    def __init__(self, encoder: TokenEncoder, documents: Iterable[Mapping[str, Any]] | None = None):
        if not (callable(getattr(encoder, 'encode', None)) or
                all(callable(getattr(encoder, method, None))
                    for method in ('encode_queries', 'encode_documents'))):
            raise TypeError('encoder must implement encode or encode_queries/encode_documents')
        self.encoder = encoder
        self._documents: dict[str, _Document] = {}
        if documents:
            self.upsert_many(documents)

    def upsert(self, document_id: str, text: str, *, metadata: Mapping[str, Any] | None = None,
               source: str = 'colbert') -> None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError('document_id must be a non-empty string')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('text must be a non-empty string')
        tokens = self._encode([text], query=False)[0]
        self._documents[document_id] = _Document(document_id, text, tokens, source,
                                                  dict(metadata or {}))

    def upsert_many(self, documents: Iterable[Mapping[str, Any]]) -> None:
        rows = list(documents)
        valid = []
        for row in rows:
            if not isinstance(row, Mapping):
                raise TypeError('document must be a mapping')
            document_id = row.get('id', row.get('memory_id', row.get('key')))
            text = row.get('text', row.get('content', row.get('body')))
            if document_id is None or text is None:
                raise ValueError('document requires id and text')
            valid.append((str(document_id), str(text), row))
        matrices = self._encode([text for _, text, _ in valid], query=False)
        if len(matrices) != len(valid):
            raise ColBERTError('encoder returned an unexpected batch size')
        for (document_id, text, row), tokens in zip(valid, matrices):
            self._documents[document_id] = _Document(
                document_id, text, tokens, str(row.get('source') or 'colbert'),
                _hit_metadata(row))

    def delete(self, document_id: str) -> bool:
        return self._documents.pop(document_id, None) is not None

    def __len__(self) -> int:
        return len(self._documents)

    def _encode(self, texts: Sequence[str], *, query: bool) -> list[TokenMatrix]:
        method = getattr(self.encoder, 'encode_queries' if query else 'encode_documents', None)
        if not callable(method):
            method = self.encoder.encode
        matrices = method(texts)
        if len(matrices) != len(texts):
            raise ColBERTError('encoder returned an unexpected batch size')
        return matrices

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return []
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError('limit must be an integer in 1..1000')
        query_tokens = self._encode([query], query=True)[0]
        scored = []
        for document in self._documents.values():
            score = maxsim(query_tokens, document.tokens)
            scored.append({'id': document.id, 'text': document.text, 'score': score,
                           'source': document.source, 'metadata': dict(document.metadata)})
        scored.sort(key=lambda row: (-row['score'], row['id']))
        return scored[:limit]


class ColBERTSearcherBackend:
    """Adapter for the official ``colbert-ai`` ``Searcher`` API.

    Pass an already-created ``Searcher`` in tests or when the host owns the
    ColBERT runtime.  When omitted, the adapter lazily imports ``colbert`` and
    opens an index.  A missing index is rejected before any query is sent so a
    deployment cannot silently fall back to an empty result set.
    """

    name = 'colbert-ai-searcher'

    def __init__(self, searcher: Any = None, *, index: str | None = None,
                 collection: Any = None, config: Any = None,
                 checkpoint: str | None = None):
        self._searcher = searcher
        self.index = index
        self.collection = collection
        self.config = config
        self.checkpoint = checkpoint
        if searcher is None and not index:
            raise ColBERTError('colbert-ai Searcher requires an existing index path')

    def _load(self):
        if self._searcher is not None:
            return self._searcher
        try:
            from colbert import Searcher
        except ImportError as exc:
            raise ColBERTError(
                'official colbert-ai backend requires the optional "colbert-ai" package') from exc
        kwargs = {'index': self.index}
        if self.collection is not None:
            kwargs['collection'] = self.collection
        if self.config is not None:
            kwargs['config'] = self.config
        if self.checkpoint is not None:
            kwargs['checkpoint'] = self.checkpoint
        try:
            self._searcher = Searcher(**kwargs)
        except Exception as exc:
            raise ColBERTError('failed to open colbert-ai index %s: %s' %
                               (self.index, type(exc).__name__)) from exc
        return self._searcher

    def _passage(self, identity: Any) -> str:
        collection = self.collection
        # An explicit path is resolved by the official Searcher into Collection.
        if collection is None or isinstance(collection, (str, bytes, os.PathLike)):
            collection = getattr(self._searcher, 'collection', None)
        if collection is None or isinstance(collection, (str, bytes, os.PathLike)):
            raise ColBERTError('colbert-ai hit has no text; provide the indexed collection')
        try:
            if isinstance(collection, Mapping):
                if identity in collection:
                    value = collection[identity]
                elif str(identity) in collection:
                    value = collection[str(identity)]
                else:
                    value = collection[int(identity)]
            else:
                pid = int(identity)
                if pid < 0 or str(pid) != str(identity):
                    raise ValueError('invalid passage id')
                value = collection[pid]
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            raise ColBERTError('colbert-ai passage is missing from collection: %s' % identity) from exc
        if not isinstance(value, str) or not value.strip():
            raise ColBERTError('colbert-ai collection passage must contain non-empty text')
        return value

    def _normalise(self, raw: Any, limit: int) -> list[dict[str, Any]]:
        def scalar(value: Any) -> Any:
            # torch/numpy scalar tensors from colbert-ai expose ``item``.
            item = getattr(value, 'item', None)
            return item() if callable(item) else value

        # Official Searcher.search commonly returns (pids, ranks, scores).
        if isinstance(raw, tuple) and len(raw) == 3:
            pids, ranks, scores = raw
            try:
                # Official 0.2.22 returns ranks=range(1, k+1), even when the
                # index yields fewer than k passages. Extra ranks are valid.
                if len(pids) != len(scores) or len(ranks) < len(pids):
                    raise ColBERTError('colbert-ai Searcher returned mismatched result lengths')
            except TypeError as exc:
                raise ColBERTError('colbert-ai Searcher returned an unsupported result shape') from exc
            rows = []
            for pid, rank, score in zip(pids[:limit], ranks[:limit], scores[:limit]):
                pid, rank, score = scalar(pid), scalar(rank), scalar(score)
                rows.append({'id': str(pid), 'text': self._passage(pid), 'score': _score(score),
                             'source': 'colbert-ai-searcher',
                             'metadata': {'rank': int(rank)}})
            return rows
        raw = _result_list(raw, 'colbert-ai Searcher')
        rows = []
        for item in raw[:limit]:
            if isinstance(item, Mapping):
                identity = item.get('id', item.get('pid', item.get('doc_id')))
                if identity is None:
                    raise ColBERTError('colbert-ai hit is missing its passage id')
                text = item.get('text', item.get('content'))
                score = item.get('score', item.get('relevance', 0.0))
                metadata = _hit_metadata(item)
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                identity, score = item[0], item[-1]
                identity = scalar(identity)
                text, metadata = None, {}
            else:
                raise ColBERTError('colbert-ai Searcher returned an unsupported hit')
            if text is None:
                text = self._passage(identity)
            if not isinstance(text, str) or not text.strip():
                raise ColBERTError('colbert-ai hit must contain non-empty text')
            rows.append({'id': str(identity), 'text': text, 'score': _score(score),
                         'source': 'colbert-ai-searcher', 'metadata': metadata})
        return rows

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError('limit must be an integer in 1..1000')
        searcher = self._load()
        try:
            raw = searcher.search(query, k=limit)
        except Exception as exc:
            raise ColBERTError('colbert-ai search failed: %s' % type(exc).__name__) from exc
        return self._normalise(raw, limit)


class ColBERTServiceBackend:
    """HTTP adapter for a ``colbert-serve``-style query endpoint.

    The endpoint receives ``{"query": ..., "k": ...}`` for POST, or the same
    fields as query parameters for GET, and may return a list or
    ``{"topk": [...]}`` (official server), ``results``, ``hits`` or ``data``.
    Unknown envelopes and hits without passage text fail explicitly.
    Only HTTPS or loopback HTTP is accepted;
    credentials belong in an explicit header mapping and are never logged.
    """

    name = 'colbert-serve'

    def __init__(self, base_url: str, *, path: str = '/search', method: str = 'POST',
                 timeout: float = 30.0, headers: Mapping[str, str] | None = None):
        parsed = urlsplit(base_url)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise ValueError('base_url must be an http(s) URL')
        if parsed.scheme == 'http' and parsed.hostname not in ('127.0.0.1', 'localhost', '::1'):
            raise ValueError('refusing plaintext remote ColBERT endpoint')
        if timeout <= 0 or not math.isfinite(float(timeout)):
            raise ValueError('timeout must be a positive finite number')
        if method.upper() not in ('GET', 'POST'):
            raise ValueError('method must be GET or POST')
        self.base_url = base_url.rstrip('/')
        self.path = '/' + path.lstrip('/')
        self.method = method.upper()
        self.timeout = float(timeout)
        self.headers = dict(headers or {})

    @staticmethod
    def _normalise(body: Any, limit: int) -> list[dict[str, Any]]:
        body = _result_list(body, 'colbert-serve')
        rows = []
        for item in body[:limit]:
            if not isinstance(item, Mapping):
                raise ColBERTError('colbert-serve returned a non-object hit')
            identity = item.get('id', item.get('pid', item.get('doc_id')))
            if identity is None:
                raise ColBERTError('colbert-serve hit is missing its passage id')
            text = item.get('text', item.get('content'))
            if not isinstance(text, str) or not text.strip():
                raise ColBERTError('colbert-serve hit must contain non-empty passage text')
            score = item.get('score', item.get('relevance', 0.0))
            rows.append({'id': str(identity), 'text': text, 'score': _score(score),
                         'source': 'colbert-serve', 'metadata': _hit_metadata(item)})
        return rows

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return []
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError('limit must be an integer in 1..1000')
        target = self.base_url + self.path
        headers = dict(self.headers)
        if self.method == 'GET':
            target += '?' + urlencode({'query': query, 'k': limit})
            request = urllib.request.Request(target, headers=headers, method='GET')
        else:
            request = urllib.request.Request(
                target,
                data=json.dumps({'query': query, 'k': limit}, ensure_ascii=False).encode('utf-8'),
                headers={'Content-Type': 'application/json', **headers}, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            raise ColBERTError('colbert-serve HTTP %s' % exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ColBERTError('colbert-serve transport error: %s' % type(exc).__name__) from exc
        except ValueError as exc:
            raise ColBERTError('colbert-serve returned invalid JSON') from exc
        return self._normalise(body, limit)


__all__ = [
    'ColBERTError', 'ColBERTBackend', 'HashingTokenEncoder',
    'TransformersColBERTEncoder', 'ColBERTSearcherBackend',
    'ColBERTServiceBackend', 'TokenEncoder', 'maxsim',
]
