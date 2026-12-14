"""Normalize partner records and paginate them."""
from ingest_rules import order_key, strictly_after
from ingest_store import page
from wire import field

def ingest(payload):
    normalized = []
    for record in payload["records"]:
        item = {"seen_at": record["seen_at"], "id": field(record, "event_id", "source_ref")}
        if strictly_after(item["seen_at"], item["id"], payload["cursor"]):
            normalized.append(item)
    ordered = sorted(normalized, key=order_key)
    return page(ordered, payload["cursor"], payload["limit"], payload["prior_ids"])
