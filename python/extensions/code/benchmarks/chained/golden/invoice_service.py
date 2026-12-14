"""Convert incoming items to journal entries."""
from invoice_rules import net_amount, tax_amount
from invoice_store import record
from wire import field

def invoice(payload):
    recorded = []
    for item in payload["items"]:
        amount = item["qty"] * field(item, "unit_cents", "unit_minor")
        net = net_amount(amount, payload["discount_bps"])
        tax = tax_amount(net, payload["tax_bps"])
        recorded.append({"net": net, "tax": tax})
    return record(recorded)
