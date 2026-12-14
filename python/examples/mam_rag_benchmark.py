"""Deterministic end-to-end MAM-RAG benchmark (no model download required)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import importlib.util
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+")


def tokens(text: str) -> list[str]:
    return [x.lower() for x in TOKEN_RE.findall(text or "")]


class CorpusBackend:
    name = "builtin"

    def __init__(self, documents: Sequence[Mapping[str, Any]]):
        self.documents = [dict(x) for x in documents]
        self.by_id = {str(x["id"]): x for x in self.documents}

    def _result(self, doc: Mapping[str, Any], score: float) -> dict[str, Any]:
        return {"id": str(doc["id"]), "text": str(doc["text"]), "score": float(score),
                "source": self.name, "metadata": {"entities": list(doc.get("entities", []))}}


class HybridBackend(CorpusBackend):
    name = "hybrid"

    def __init__(self, documents: Sequence[Mapping[str, Any]]):
        super().__init__(documents)
        self.doc_tokens = {str(x["id"]): Counter(tokens(str(x["text"]))) for x in self.documents}
        self.df = Counter()
        for counts in self.doc_tokens.values():
            self.df.update(counts.keys())

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        q = Counter(tokens(query)); n = max(1, len(self.documents)); ranked = []
        for doc in self.documents:
            counts = self.doc_tokens[str(doc["id"])]
            score = 0.0
            for term, qtf in q.items():
                tf = counts.get(term, 0)
                if tf:
                    score += (math.log((n + 1) / (self.df.get(term, 0) + 1)) + 1.0) * min(tf, 2) * min(qtf, 2)
            ranked.append(self._result(doc, score / max(1, len(q))))
        return sorted(ranked, key=lambda x: (-x["score"], x["id"]))[:limit]


class GraphBackend(CorpusBackend):
    name = "graph"

    def __init__(self, documents: Sequence[Mapping[str, Any]]):
        super().__init__(documents); self.entity_to_docs = defaultdict(set)
        for doc in self.documents:
            for entity in doc.get("entities", []):
                self.entity_to_docs[str(entity).lower()].add(str(doc["id"]))

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        q = set(tokens(query)); scores = Counter()
        for entity, doc_ids in self.entity_to_docs.items():
            overlap = len(q & set(tokens(entity)))
            for doc_id in doc_ids:
                scores[doc_id] += 2.0 * overlap
        for doc in self.documents:
            doc_id = str(doc["id"]); scores[doc_id] += 0.15 * len(q & set(tokens(str(doc["text"]))))
        ranked = [self._result(self.by_id[k], v) for k, v in scores.items()]
        return sorted(ranked, key=lambda x: (-x["score"], x["id"]))[:limit]


class RaptorBackend(CorpusBackend):
    name = "raptor"

    def __init__(self, documents: Sequence[Mapping[str, Any]]):
        super().__init__(documents); self.summary_tokens = {str(x["id"]): set(tokens(str(x.get("summary", "")))) for x in self.documents}

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        q = set(tokens(query)); ranked = []
        for doc in self.documents:
            summary = self.summary_tokens[str(doc["id"])]
            score = 2.0 * len(q & summary) + 0.25 * len(q & set(tokens(str(doc["text"]))))
            ranked.append(self._result(doc, score))
        return sorted(ranked, key=lambda x: (-x["score"], x["id"]))[:limit]


class ColBERTReferenceBackend(CorpusBackend):
    """Reference late-interaction backend; optional learned ColBERT is reported separately."""
    name = "colbert-reference"

    def __init__(self, documents: Sequence[Mapping[str, Any]]):
        super().__init__(documents); self.doc_tokens = {str(x["id"]): tokens(str(x["text"])) for x in self.documents}

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        q = tokens(query); ranked = []
        for doc in self.documents:
            d = self.doc_tokens[str(doc["id"])]
            score = sum(1.0 if term in d else 0.0 for term in q) / max(1, len(q))
            ranked.append(self._result(doc, score))
        return sorted(ranked, key=lambda x: (-x["score"], x["id"]))[:limit]


class IterativeBackend(HybridBackend):
    name = "iterative"

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        first = super().search(query, limit=limit * 2)
        hints = " ".join(dict.fromkeys(sum((tokens(x["text"])[:4] for x in first[:3]), [])))
        return super().search(query + " " + hints, limit=limit)


def load_fixture(path: Path | None = None) -> dict[str, Any]:
    path = path or Path(__file__).with_name("data") / "mam_rag_benchmark.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _dcg(values: Sequence[int]) -> float:
    return sum(x / math.log2(i + 2) for i, x in enumerate(values))


def metrics(ranked_ids: Sequence[str], relevant: set[str], k: int) -> dict[str, float]:
    hits = [1 if x in relevant else 0 for x in ranked_ids[:k]]
    rr = next((1.0 / i for i, hit in enumerate(hits, 1) if hit), 0.0)
    ideal = _dcg([1] * min(len(relevant), k))
    return {"recall_at_k": sum(hits) / max(1, len(relevant)), "precision_at_k": sum(hits) / max(1, k),
            "mrr": rr, "ndcg_at_k": _dcg(hits) / ideal if ideal else 0.0}


def average(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    return {key: sum(float(row[key]) for row in rows) / max(1, len(rows)) for key in rows[0]} if rows else {}


def _learned_backend_status() -> dict[str, Any]:
    """Detect optional learned/external adapters without importing heavy deps eagerly."""
    status = {"available": False, "dependencies_available": False, "implementation": "deterministic-reference", "warnings": []}
    missing = [name for name in ("torch", "transformers") if importlib.util.find_spec(name) is None]
    if missing:
        status["warnings"] = ["missing optional dependencies: " + ", ".join(missing), "model weights are not downloaded by this benchmark"]
    else:
        status["dependencies_available"] = True; status["implementation"] = "optional-transformers-colbert"; status["warnings"] = ["dependencies are present but no checkpoint was loaded; run a configured model benchmark"]
    return status


def build_backends(documents: Sequence[Mapping[str, Any]], *, graph_endpoint: str | None = None,
                   raptor_endpoint: str | None = None, colbert_endpoint: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build real project adapters in local/reference mode and report status."""
    backends: dict[str, Any] = {"hybrid": HybridBackend(documents), "iterative": IterativeBackend(documents)}
    status: dict[str, Any] = {}
    try:
        from moyuan.graph_raptor import GraphRAGBackend, RaptorBackend
        graph = GraphRAGBackend(endpoint=graph_endpoint) if graph_endpoint else GraphRAGBackend(documents=documents)
        raptor = RaptorBackend(endpoint=raptor_endpoint) if raptor_endpoint else RaptorBackend(documents=documents)
        backends["graph"] = graph
        backends["hierarchical"] = raptor
        status["graph"] = {"available": True, "implementation": "moyuan.graph_raptor.GraphRAGBackend",
                            "mode": graph.availability.get("mode", "local"),
                            "warnings": [] if graph_endpoint else ["local entity/co-occurrence reference; configure endpoint or official CLI for external GraphRAG"]}
        status["raptor"] = {"available": True, "implementation": "moyuan.graph_raptor.RaptorBackend",
                             "mode": raptor.availability.get("mode", "local"),
                             "warnings": [] if raptor_endpoint else ["local multi-level reference; configure endpoint, tree_path, or engine for external RAPTOR"]}
    except Exception as exc:
        backends["graph"] = GraphBackend(documents); backends["hierarchical"] = RaptorBackend(documents)
        warning = f"native GraphRAG/RAPTOR adapters unavailable: {type(exc).__name__}"
        status["graph"] = {"available": False, "implementation": "deterministic-reference-fallback", "warnings": [warning]}
        status["raptor"] = {"available": False, "implementation": "deterministic-reference-fallback", "warnings": [warning]}
    try:
        from moyuan.adapters.colbert import ColBERTBackend, ColBERTServiceBackend, HashingTokenEncoder
        if colbert_endpoint:
            parsed = urlsplit(colbert_endpoint)
            service_base = f"{parsed.scheme}://{parsed.netloc}"
            service_path = parsed.path if parsed.path and parsed.path != "/" else "/search"
            colbert = ColBERTServiceBackend(service_base, path=service_path)
        else:
            colbert = ColBERTBackend(HashingTokenEncoder(dim=64), documents=documents)
        backends["colbert"] = colbert
        status["colbert"] = {"available": True, "implementation": "moyuan.adapters.colbert.ColBERTServiceBackend" if colbert_endpoint else "moyuan.adapters.colbert.ColBERTBackend",
                              "mode": "http" if colbert_endpoint else "hashing-reference",
                              "warnings": [] if colbert_endpoint else ["HashingTokenEncoder is deterministic and not a learned checkpoint"]}
    except Exception as exc:
        backends["colbert"] = ColBERTReferenceBackend(documents)
        status["colbert"] = {"available": False, "implementation": "deterministic-reference-fallback", "warnings": [f"native ColBERT adapter unavailable: {type(exc).__name__}"]}
    return backends, status


def run_benchmark(fixture: Mapping[str, Any], k: int = 3, *, graph_endpoint: str | None = None,
                  raptor_endpoint: str | None = None, colbert_endpoint: str | None = None) -> dict[str, Any]:
    docs = fixture["documents"]; queries = fixture["queries"]
    backends, adapter_status = build_backends(docs, graph_endpoint=graph_endpoint,
                                               raptor_endpoint=raptor_endpoint,
                                               colbert_endpoint=colbert_endpoint)
    try:
        from moyuan.adaptive_retrieval import AdaptiveRetrievalController
        controller = AdaptiveRetrievalController(backends)
        controller_error = None
    except Exception as exc:  # pragma: no cover - broken installation only
        controller = None; controller_error = f"{type(exc).__name__}: {exc}"
    report: dict[str, Any] = {"k": k, "documents": len(docs), "queries": len(queries),
                              "fixture": "examples/data/mam_rag_benchmark.json", "backends": {},
                              "external_endpoints": {"graph": bool(graph_endpoint), "raptor": bool(raptor_endpoint), "colbert": bool(colbert_endpoint)},
                              "adapter_status": adapter_status,
                              "learned_colbert": _learned_backend_status(),
                              "controller": {"available": controller is not None}}
    for name, backend in backends.items():
        rows = []; details = []; started = time.perf_counter()
        for query in queries:
            q_start = time.perf_counter(); ranked = backend.search(query["text"], limit=k)
            latency_ms = (time.perf_counter() - q_start) * 1000.0
            ranked_ids = [str(item["id"]) for item in ranked]; row = metrics(ranked_ids, set(query["relevant"]), k)
            rows.append(row); details.append({"query_id": query["id"], "ranked_ids": ranked_ids,
                "relevant": query["relevant"], "latency_ms": latency_ms, **row})
        status_key = "raptor" if name == "hierarchical" else name
        report["backends"][name] = {"implementation": adapter_status.get(status_key, {}).get("implementation", "deterministic-reference"), "metrics": average(rows),
            "details": details, "total_latency_ms": (time.perf_counter() - started) * 1000.0}
    if controller is not None:
        rows = []; details = []
        for query in queries:
            q_start = time.perf_counter(); output = controller.retrieve(query["text"], limit=k)
            latency_ms = (time.perf_counter() - q_start) * 1000.0; ranked_ids = [item.id for item in output["evidence"]]
            row = metrics(ranked_ids, set(query["relevant"]), k); rows.append(row)
            plan = output["plan"]
            details.append({"query_id": query["id"], "ranked_ids": ranked_ids, "relevant": query["relevant"],
                "route": plan.strategy, "stop_reason": output["stop_reason"], "trace": output["trace"],
                "latency_ms": latency_ms, **row})
        report["controller"].update({"implementation": "moyuan.AdaptiveRetrievalController", "metrics": average(rows), "details": details})
    else:
        report["controller"]["error"] = controller_error
    return report


def markdown_report(report: Mapping[str, Any]) -> str:
    external = any(report.get("external_endpoints", {}).values())
    lines = ["# MAM-RAG 检索质量基准", "", f"- 语料：{report['documents']} 篇；问题：{report['queries']} 条；k={report['k']}",
             "- 运行方式：调用已配置的外部端点；后端接口和 MAM-RAG 路由均实际执行。" if external else "- 运行方式：无模型下载、无网络请求；后端接口和 MAM-RAG 路由均实际执行。", "",
             "| 后端 | 实现 | Recall@k | Precision@k | MRR | nDCG@k |", "|---|---|---:|---:|---:|---:|"]
    for name, value in report["backends"].items():
        m = value["metrics"]; lines.append(f"| {name} | {value['implementation']} | {m['recall_at_k']:.3f} | {m['precision_at_k']:.3f} | {m['mrr']:.3f} | {m['ndcg_at_k']:.3f} |")
    controller = report["controller"]
    if controller.get("metrics"):
        m = controller["metrics"]; lines.append(f"| MAM-RAG controller | {controller['implementation']} | {m['recall_at_k']:.3f} | {m['precision_at_k']:.3f} | {m['mrr']:.3f} | {m['ndcg_at_k']:.3f} |")
    lines.extend(["", "## 后端可用性", "", "| 后端 | available | mode / implementation | warnings |", "|---|---:|---|---|"])
    for name, value in report.get("adapter_status", {}).items():
        lines.append(f"| {name} | {str(value.get('available', False)).lower()} | {value.get('mode', value.get('implementation', ''))} | {'; '.join(value.get('warnings', [])) or '无'} |")
    learned = report.get("learned_colbert", {})
    lines.append(f"| learned ColBERT | {str(learned.get('available', False)).lower()} | {learned.get('implementation', '')} | {'; '.join(learned.get('warnings', [])) or '无'} |")
    if controller.get("metrics"):
        lines.extend(["", "## 路由轨迹"])
        for detail in controller["details"]:
            lines.append(f"- `{detail['query_id']}` → `{detail['route']}`，stop=`{detail['stop_reason']}`，命中=`{','.join(detail['ranked_ids']) or '无'}`")
    lines.extend(["", "这些 deterministic-reference backend 用于离线回归，不代表生产模型效果；生产 GraphRAG、RAPTOR、ColBERT 后端在同一 `search(query, limit)` 协议下替换它们。", ""])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--fixture", type=Path, default=None)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--graph-endpoint", default=None, help="GraphRAG-compatible HTTP endpoint")
    parser.add_argument("--raptor-endpoint", default=None, help="RAPTOR-compatible HTTP endpoint")
    parser.add_argument("--colbert-endpoint", default=None, help="ColBERT service HTTP endpoint")
    args = parser.parse_args(argv)
    if args.k < 1: parser.error("--k must be positive")
    report = run_benchmark(load_fixture(args.fixture), k=args.k, graph_endpoint=args.graph_endpoint,
                           raptor_endpoint=args.raptor_endpoint, colbert_endpoint=args.colbert_endpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "mam_rag_results.json"; md_path = args.output_dir / "mam_rag_results.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "controller": report["controller"].get("metrics")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
