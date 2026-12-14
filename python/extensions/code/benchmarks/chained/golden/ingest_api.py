"""Partner feed entry point."""
from ingest_service import ingest

def run(payload):
    return ingest(payload)
