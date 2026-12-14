"""Reservations entry point."""
from booking_service import book

def run(payload):
    return book(payload)
