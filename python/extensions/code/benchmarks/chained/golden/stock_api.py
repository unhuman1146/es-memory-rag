"""Warehouse API boundary."""
from stock_service import estimate, reserve

def run(payload):
    return reserve(payload)

def preview(payload):
    return estimate(payload)
