"""Time semantics for temporary reservations."""

def deadline(now, ttl_minutes):
    """Convert hold minutes into a UTC epoch deadline in seconds."""
    return now + ttl_minutes * 60

def active(expires_at, now):
    """At the expiration instant the hold no longer consumes capacity."""
    return expires_at > now
