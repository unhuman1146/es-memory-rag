"""Expand catalog bundles before reserving inventory."""

def demand(catalog, sku, quantity):
    """Return total units per leaf SKU. A leaf can occur along several paths."""
    if sku not in catalog:
        return {sku: quantity}
    totals = {}
    for part, multiplier in catalog[sku]:
        expanded = demand(catalog, part, quantity * multiplier)
        for leaf, units in expanded.items():
            totals[leaf] = totals.get(leaf, 0) + units
    return totals

def required_units(catalog, sku, quantity):
    """Count units of stock that a catalog request will consume."""
    return sum(demand(catalog, sku, quantity).values())
