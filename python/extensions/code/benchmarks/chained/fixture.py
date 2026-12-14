"""Seed faults and validate their targets before running the live comparison."""
from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
TICKETS = ("stock", "invoice", "dispatch", "ingest", "booking")
PROVIDER_OLD = '    return record[legacy]\n'
PROVIDER_UPDATE = '    return record[current] if current in record else record[legacy]\n'


@dataclass(frozen=True)
class Fault:
    case: str
    path: str
    before: str
    after: str


FAULTS = (
    Fault("stock.quantity", "stock_rules.py", "quantity * multiplier", "quantity"),
    Fault("stock.atomic", "stock_store.py",
          "    if any(remaining.get(sku, 0) < units for sku, units in requirements.items()):\n"
          "        return remaining, False\n"
          "    for sku, units in requirements.items():\n"
          "        remaining[sku] -= units\n",
          "    for sku, units in requirements.items():\n"
          "        if remaining.get(sku, 0) < units:\n"
          "            return remaining, False\n"
          "        remaining[sku] -= units\n"),
    Fault("stock.hidden", "stock_rules.py", "totals.get(leaf, 0) + units", "units"),
    Fault("invoice.rounding", "invoice_rules.py", "(numerator + 5_000) // 10_000", "numerator // 10_000"),
    Fault("invoice.tax", "invoice_service.py", 'tax_amount(net, payload["tax_bps"])',
          'tax_amount(amount, payload["tax_bps"])'),
    Fault("invoice.hidden", "invoice_rules.py", "return magnitude if amount >= 0 else -magnitude",
          "return magnitude"),
    Fault("dispatch.backoff", "dispatch_rules.py", "500 * (2 ** attempt)", "500 * (attempt + 1)"),
    Fault("dispatch.checkpoint", "dispatch_store.py", 'if not result["delivered"]:\n            break',
          'if not result["delivered"]:\n            continue'),
    Fault("dispatch.hidden", "dispatch_rules.py", "return min(delay, 30_000)", "return delay"),
    Fault("ingest.tie", "ingest_rules.py", "(seen_at, event_id) > tuple(cursor)", "seen_at > cursor[0]"),
    Fault("ingest.page", "ingest_store.py", "        if len(chosen) >= limit:\n            break\n",
          '        if len(chosen) >= limit:\n            watermark = [item["seen_at"], item["id"]]\n'
          '            continue\n'),
    Fault("ingest.hidden", "ingest_store.py", "known = set(prior_ids)", "known = set()"),
    Fault("booking.ttl", "booking_rules.py", "ttl_minutes * 60", "ttl_minutes"),
    Fault("booking.retry", "booking_store.py", 'kept = [hold for hold in holds if hold["ref"] != item["ref"]]',
          "kept = list(holds)"),
    Fault("booking.hidden", "booking_rules.py", "expires_at > now", "expires_at >= now"),
)


def fingerprint(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError("fixture replacement must match exactly once")
    return text.replace(old, new, 1)


def healthy() -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8") for path in sorted((HERE / "golden").glob("*.py"))}


def version_two(files: dict[str, str]) -> dict[str, str]:
    return {**files, "wire.py": replace_once(files["wire.py"], PROVIDER_OLD, PROVIDER_UPDATE)}


def seed(files: dict[str, str], faults=FAULTS) -> dict[str, str]:
    contents = dict(files)
    for fault in faults:
        contents[fault.path] = replace_once(contents[fault.path], fault.before, fault.after)
    return contents


def public_cases() -> list[dict]:
    return json.loads((HERE / "public.json").read_bytes())


def hidden_cases() -> list[dict]:
    return json.loads((HERE / "hidden.json").read_bytes())


def masked_fingerprints() -> dict:
    files = [HERE / "public.json", HERE / "hidden.json", Path(__file__), HERE / "worker.py"]
    return {p.name: fingerprint(p.read_bytes()) for p in files}


def edges(files: dict[str, str]) -> list[tuple[str, str]]:
    """Collect direct calls resolved by the fixture's static imports."""
    trees = {Path(path).stem: ast.parse(source) for path, source in files.items()}
    ids = {f"{module}:{node.name}" for module, tree in trees.items()
           for node in tree.body if isinstance(node, ast.FunctionDef)}
    result = set()
    for module, tree in trees.items():
        imports = {alias.asname or alias.name: f"{node.module}:{alias.name}"
                   for node in tree.body if isinstance(node, ast.ImportFrom)
                   for alias in node.names}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                for ref in ast.walk(node):
                    if isinstance(ref, ast.Call) and isinstance(ref.func, ast.Name):
                        callee = imports.get(ref.func.id, f"{module}:{ref.func.id}")
                        if callee in ids:
                            result.add((f"{module}:{node.name}", callee))
    return sorted(result)
