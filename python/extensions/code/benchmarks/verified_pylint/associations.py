"""Rank repair evidence from the current public observations and executed code."""
from __future__ import annotations

import ast
import math
from collections import Counter, defaultdict

from .source_plan import words


def _attributes(source):
    module = ast.parse("if True:\n" + source if source[:1].isspace() else source)
    reads, writes, updates = set(), set(), set()
    for node in ast.walk(module):
        if isinstance(node, ast.Attribute) and "_" in node.attr:
            (writes if isinstance(node.ctx, ast.Store) else reads).add(node.attr)
        target = None
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            target = node.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {
            "add", "append", "extend", "insert", "setdefault", "update",
        }:
            target = node.func.value
            if isinstance(target, ast.Subscript):
                target = target.value
        if isinstance(target, ast.Attribute) and "_" in target.attr:
            updates.add(target.attr)
    return reads - writes - updates, writes, updates


def associate(snapshot, rows, prefixes, issue, public, proposed, files, requested, tried):
    failing = [row for row in rows if not row["passed"]]
    relevant = failing or rows
    executed = {key for row in relevant for key, _ in row["symbols"]}
    call_edges = {
        (caller, callee) for row in relevant for caller, callee in row.get("calls", ())
        if caller != callee and caller in snapshot.blocks and callee in snapshot.blocks
    }
    terms = words(" ".join([issue, public, *(row["observed"] for row in relevant)]))
    blocks = snapshot.blocks
    scope = {*files, *requested}
    neighbors = {key for pair in call_edges for key in pair
                 if any(blocks[endpoint].path in scope for endpoint in pair)}
    symbols = {
        key for key in executed | set(proposed)
        if key in blocks and (blocks[key].path in scope or key in neighbors
                              or blocks[key].path.startswith(prefixes))
        and blocks[key].contract.startswith(("def ", "async def ")) and len(blocks[key].source) <= 10_000
    }
    if not symbols:
        return proposed, files, {"focus": proposed[0], "evidence": []}

    readers = defaultdict(set)
    writers = defaultdict(set)
    mutations = set()
    scores = {}
    evidence = defaultdict(list)
    for key in sorted(symbols):
        block = blocks[key]
        name = key.partition(":")[2]
        scores[key] = (2 * len(terms & words(name)) + min(6, len(terms & words(block.source)))
                       + int(key in executed) + 2 * int(block.path in requested))
        if name.rpartition(".")[2] in {"__init__", "register", "open", "close"}:
            scores[key] -= 8
        if key in proposed:
            scores[key] += 2 / (1 + proposed.index(key))
        if key not in executed:
            continue
        access, stores, updates = _attributes(block.source)
        for field in access:
            readers[field].add(key)
        for field in stores | updates:
            writers[field].add(key)
        mutations.update((key, field) for field in updates)

    # A shared attribute spelling is a static link, even when both endpoints
    # ran. Prefer specific names and corroboration from the current failure.
    related = defaultdict(set)
    boost = defaultdict(float)
    for field in sorted(writers.keys() & readers.keys()):
        uses = writers[field] | readers[field]
        field_terms = terms & words(field)
        if not field_terms or len(uses) > 8:
            continue
        for writer in sorted(writers[field]):
            for reader in sorted(readers[field]):
                if writer == reader:
                    continue
                strength = 16 if (writer, field) in mutations else 6
                boost[writer] = max(boost[writer], strength / math.sqrt(len(uses)))
                boost[reader] = max(boost[reader], 3 / math.sqrt(len(uses)))
                evidence[writer].append(("shared attribute", field, reader))
                evidence[reader].append(("shared attribute", field, writer))
                related[writer].add(reader)
                related[reader].add(writer)

    for key in symbols:
        scores[key] += boost[key]

    direct = defaultdict(set)
    for caller, callee in sorted(call_edges):
        if caller in symbols and callee in symbols:
            direct[caller].add(callee)
            direct[callee].add(caller)
    ranked = sorted(symbols, key=lambda key: (
        key in tried,
        -(scores[key] + min(4, max((scores[other] for other in direct[key]), default=0) / 3)),
        len(blocks[key].source), key,
    ))
    focus = ranked[0]
    close = sorted(related[focus] | direct[focus], key=lambda key: (-scores[key], key))
    selected = tuple(dict.fromkeys([focus, *close[:3], *ranked[1:6], *proposed]))[:8]
    paths = tuple(dict.fromkeys([blocks[focus].path, *(blocks[key].path for key in close[:3]), *files]))
    report = {
        "focus": focus,
        "evidence": evidence[focus][:4],
        "observed_calls": [edge for edge in sorted(call_edges) if focus in edge][:6],
        "tried": sorted(tried),
    }
    return selected, paths[:9], report
