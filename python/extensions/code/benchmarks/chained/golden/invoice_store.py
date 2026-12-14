"""Build and summarize an invoice journal."""

def record(lines):
    """Report net, tax and gross from the same recorded line amounts."""
    net = sum(line["net"] for line in lines)
    tax = sum(line["tax"] for line in lines)
    return {"lines": lines, "net": net, "tax": tax, "gross": net + tax}

def taxable_lines(lines):
    return [line for line in lines if line["tax"] != 0]
