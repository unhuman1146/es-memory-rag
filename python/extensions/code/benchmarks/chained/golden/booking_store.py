"""Persist holds and count remaining capacity."""
from booking_rules import active

def upsert(holds, item):
    """One live record per reference; a retry replaces the earlier record."""
    kept = [hold for hold in holds if hold["ref"] != item["ref"]]
    return kept + [item]

def remaining(capacity, holds, now):
    held = sum(hold["units"] for hold in holds if active(hold["expires_at"], now))
    return capacity - held
