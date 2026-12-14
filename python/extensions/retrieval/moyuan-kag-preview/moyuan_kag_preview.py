"""Opt-in two-hop evidence retrieval for the Moyuan 2.4.7 adaptive adapter.

Pass ProjectCityAdapter as MemoryService's adapter_factory for an isolated
profile. Each returned record retains the host's source IDs and revision.
"""
import json
import re
from collections import defaultdict

from moyuan.adaptive_memory import AdaptiveMemoryAdapter
from moyuan.retrieval import hydrate_candidate
from moyuan.version import __version__


NAME = r"[A-Za-z0-9\u4e00-\u9fff·-]{1,32}"
QUESTION = re.compile(rf"(?P<project>{NAME})项目(?:的)?负责人(?:现在)?在哪(?:座城市|个城市|里|儿)工作[？?]?")
LEAD = re.compile(rf"({NAME})项目的负责人(是|不是)({NAME})[。.]?")
CITY = re.compile(rf"({NAME}?)(不在|在)({NAME})工作[。.]?")
EN_NAME = r"[A-Za-z]{1,24}(?:[ -][A-Za-z]{1,24}){0,2}"
EN_QUESTION = re.compile(rf"Where does the lead of Project (?P<project>{EN_NAME}) work\??", re.I)
EN_LEAD = re.compile(rf"The lead of Project ({EN_NAME}) (is not|is) ({EN_NAME})\.?", re.I)
EN_CITY = re.compile(rf"({EN_NAME}) (does not work in|works in) ({EN_NAME})\.?", re.I)


def statements(doc):
    """Only parse explicit statements visible in this exact projected revision."""
    text = doc["text"].strip()
    if text.startswith("{"):
        try:
            facts = json.loads(text)["facts"]
        except (ValueError, KeyError, TypeError):
            return
        if isinstance(facts, list):
            for fact in facts:
                if (isinstance(fact, dict) and fact.get("predicate") == "原话"
                        and fact.get("negated") is False and isinstance(fact.get("object"), str)
                        and isinstance(fact.get("source_ids"), list) and fact["source_ids"]
                        and all(s in doc["metadata"]["source_ids"] for s in fact["source_ids"])):
                    yield fact["object"].strip()
    else:
        match = re.fullmatch(r"(?:请)?记住[:：]\s*([^\n]+)", text)
        yield match[1] if match else text


def unique_link(edges):
    positives = {target for target, positive, _ in edges if positive}
    if len(positives) != 1:
        return None
    target = positives.pop()
    if any(other == target and not positive for other, positive, _ in edges):
        return None
    record = next(doc for other, positive, doc in edges if other == target and positive)
    return target, record


class ProjectCityAdapter(AdaptiveMemoryAdapter):
    """A local preview restricted to one explicit relation schema."""

    def __init__(self, engine):
        if __version__ != "2.4.7":
            raise ValueError("Preview requires the verified Moyuan 2.4.7 adapter API")
        super().__init__(engine)

    def search(self, query, acl_filter=None, limit=10):
        if self._closed:
            raise RuntimeError("adapter is closed")
        if not self.owner or (acl_filter or {}).get("requester") != self.owner:
            return []
        query_text = query.strip() if isinstance(query, str) else ""
        target = QUESTION.fullmatch(query_text) or EN_QUESTION.fullmatch(query_text)
        if target is None:
            return super().search(query, acl_filter, limit)
        if type(limit) is not int or limit < 2:
            return []
        self.last_result, self._reranker = None, None
        # Read the already authorized, current projection. An incomplete view
        # cannot resolve ambiguity with confidence.
        docs = self._documents()
        pending = self.engine.db.execute(
            "SELECT 1 FROM outbox o JOIN memories m ON m.id=o.memory_id "
            "WHERE m.owner=? AND o.ack=0 LIMIT 1", (self.owner,)
        ).fetchone()
        if pending or len(docs) >= self.max_documents:
            return []
        leads, cities = [], defaultdict(list)
        for doc in docs:
            if not doc["metadata"].get("source_ids"):
                continue
            for statement in statements(doc):
                lead = LEAD.fullmatch(statement) or EN_LEAD.fullmatch(statement)
                if lead and lead[1].casefold() == target["project"].casefold():
                    leads.append((lead[3].casefold(), lead[2].casefold() in {"是", "is"}, doc))
                city = CITY.fullmatch(statement) or EN_CITY.fullmatch(statement)
                if city:
                    cities[city[1].casefold()].append((city[3].casefold(), city[2].casefold() in {"在", "works in"}, doc))
        lead = unique_link(leads)
        city = unique_link(cities[lead[0]]) if lead else None
        if not city:
            return []
        result = {}
        for doc in (lead[1], city[1]):
            row = self._row(doc["id"], doc["metadata"]["revision"])
            if row is None:
                return []
            result[row["id"]] = hydrate_candidate(row, {"score": 1.0, "relevance": 1.0})
        if sum(len(item["text"]) for item in result.values()) > self.budget.max_evidence_chars:
            return []
        return list(result.values())
