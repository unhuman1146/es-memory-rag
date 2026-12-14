"""Read a versioned provider record."""

def field(record, legacy, current):
    """Resolve a provider field; use this helper at the boundary."""
    return record[legacy]
