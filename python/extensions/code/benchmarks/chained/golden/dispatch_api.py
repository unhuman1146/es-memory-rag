"""Shipping adapter used by the public workflow."""
from dispatch_service import dispatch

def run(payload):
    return dispatch(payload)
