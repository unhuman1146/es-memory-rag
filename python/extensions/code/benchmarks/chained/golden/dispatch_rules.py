"""Retry scheduling policy for a shipping outbox."""

def backoff_ms(attempt):
    """Try exponentially later, with a fixed 30-second cap."""
    delay = 500 * (2 ** attempt)
    return min(delay, 30_000)

def can_retry(attempt, limit):
    return attempt < limit
