"""Translate carrier envelopes and build the outbox result."""
from dispatch_rules import backoff_ms
from dispatch_store import checkpoint
from wire import field

def dispatch(payload):
    results = []
    for job in sorted(payload["jobs"], key=lambda row: row["sequence"]):
        item = {
            "sequence": job["sequence"],
            "tracking": field(job, "tracking_id", "dispatch_ref"),
            "delivered": job["delivered"],
            "retry_ms": 0 if job["delivered"] else backoff_ms(job["attempt"]),
        }
        results.append(item)
    return {"cursor": checkpoint(payload["cursor"], results), "results": results}
