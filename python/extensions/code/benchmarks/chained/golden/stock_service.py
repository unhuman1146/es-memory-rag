"""Coordinate bundle expansion and stock changes."""
from stock_rules import demand
from stock_store import allocate
from wire import field

def reserve(payload):
    record = payload["request"]
    quantity = field(record, "quantity", "units")
    needs = demand(payload["catalog"], record["sku"], quantity)
    remaining, accepted = allocate(payload["supply"], needs)
    return {"accepted": accepted, "remaining": remaining, "requirements": needs}

def estimate(payload):
    record = payload["request"]
    return demand(payload["catalog"], record["sku"], field(record, "quantity", "units"))
