"""Invoice monetary rules. Values are minor units and basis points."""

def net_amount(amount, discount_bps):
    """Round magnitude half up and preserve the sign on a credit line."""
    numerator = abs(amount) * (10_000 - discount_bps)
    magnitude = (numerator + 5_000) // 10_000
    return magnitude if amount >= 0 else -magnitude

def tax_amount(net, tax_bps):
    """Calculate tax on the discounted net amount with symmetric rounding."""
    rounded = (abs(net) * tax_bps + 5_000) // 10_000
    return rounded if net >= 0 else -rounded
