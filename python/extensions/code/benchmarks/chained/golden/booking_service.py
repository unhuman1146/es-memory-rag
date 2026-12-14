"""Create or replace temporary capacity reservations."""
from booking_rules import deadline
from booking_store import remaining, upsert
from wire import field

def book(payload):
    holds = list(payload["holds"])
    now = payload["now"]
    for request in payload["requests"]:
        hold = {
            "ref": field(request, "request_id", "booking_ref"),
            "units": request["units"],
            "expires_at": deadline(now, request["ttl_minutes"]),
        }
        holds = upsert(holds, hold)
    return {"holds": holds, "available": remaining(payload["capacity"], holds, now)}
