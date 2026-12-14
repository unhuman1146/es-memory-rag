"""Apply an all-or-nothing inventory reservation."""

def allocate(supply, requirements):
    """Insufficient stock leaves all quantities unchanged."""
    remaining = dict(supply)
    if any(remaining.get(sku, 0) < units for sku, units in requirements.items()):
        return remaining, False
    for sku, units in requirements.items():
        remaining[sku] -= units
    return remaining, True

def plan_restocks(remaining, limits):
    """List stock ids that fell below the restock threshold."""
    return sorted(sku for sku, limit in limits.items() if remaining.get(sku, 0) < limit)
