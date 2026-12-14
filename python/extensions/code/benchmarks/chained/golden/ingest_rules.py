"""Keys for a strictly ordered import stream."""

def strictly_after(seen_at, event_id, cursor):
    """Allow events at the same timestamp when their next id is higher."""
    return (seen_at, event_id) > tuple(cursor)

def order_key(row):
    return (row["seen_at"], row["id"])
