"""Build a page of acknowledged new events."""

def page(observed, cursor, limit, prior_ids):
    """Replay is idempotent across pages; advance only to the last emitted row."""
    known = set(prior_ids)
    chosen = []
    watermark = list(cursor)
    for item in observed:
        if item["id"] in known:
            continue
        if len(chosen) >= limit:
            break
        chosen.append(item["id"])
        known.add(item["id"])
        watermark = [item["seen_at"], item["id"]]
    return {"ids": chosen, "cursor": watermark}

def has_more(observed, limit):
    return len(observed) > limit
