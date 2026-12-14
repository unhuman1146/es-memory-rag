"""Track the highest acknowledged contiguous dispatch sequence."""

def checkpoint(cursor, results):
    """An unsuccessful delivery blocks cursor advancement past that entry."""
    for result in results:
        if not result["delivered"]:
            break
        cursor = result["sequence"]
    return cursor

def pending(results):
    return [record["sequence"] for record in results if not record["delivered"]]
