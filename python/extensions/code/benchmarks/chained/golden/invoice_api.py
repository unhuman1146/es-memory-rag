"""Billing API boundary."""
from invoice_service import invoice

def run(payload):
    return invoice(payload)
