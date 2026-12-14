"""Select related source files and functions using only public task evidence."""
import math
import re
from collections import Counter

from moyuan.adapters.context_pager import estimate_tokens


STOP_WORDS = set("""
    and the with for this these does using how that from self pylint python output example
    expected version behavior when about problem issue name line lines argument used args data default
    use also result class def not none value pass same init run
""".split())


def words(text):
    joined = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return set(re.findall(r"[a-z][a-z0-9]{2,}", joined.lower())) - STOP_WORDS


def plan(snapshot, rows, prefixes, issue, public, requested, input_limit):
    flags = words(" ".join(re.findall(r"--[a-z][a-z0-9-]+", issue + public)))
    option_names = set(re.findall(r"[a-z][a-z0-9]+(?:-[a-z][a-z0-9]+)+", issue + public))
    terms = words(issue.splitlines()[0] + " " + public)
    traceback_names = set(re.findall(r"\bin ([a-zA-Z_][a-zA-Z0-9_]+)\s", issue))
    traceback_paths = set(re.findall(r"\bpylint/[a-zA-Z0-9_/]+\.py\b", issue.replace("\\", "/")))
    observed = {symbol for row in rows for symbol, _ in row["symbols"]}
    paths = {path: source for path, source in snapshot.files.items()
             if path.startswith(prefixes) or path in requested or path in traceback_paths}
    active_paths = Counter(snapshot.blocks[key].path for key in observed
                           if key in snapshot.blocks and not key.endswith(
                               (".__init__", ":__init__", ":register", ".open", ".close")))
    vocabulary = {path: words(source.source) for path, source in paths.items()}
    prevalence = Counter(word for group in vocabulary.values() for word in terms & group)

    def match(group):
        return sum(math.log1p(len(paths) / (1 + prevalence[word])) for word in terms & group)

    def block_priority(key):
        block = snapshot.blocks[key]
        name = words(key)
        body = words(block.source)
        named = key.split(":")[-1].split(".")[-1] in traceback_names
        return (match(name) * 3.5 + len(flags & name) * 4 + len(flags & body) * 2
                + (key in observed) * 3 + named * 15 + min(12, match(body))
                + (block.path in requested) * 5 + min(8, active_paths[block.path]))

    candidates = (key for key, block in snapshot.blocks.items()
                  if block.path in paths and 22 <= len(block.source) <= 10_000)
    ranked = sorted(candidates, key=lambda key: (block_priority(key), key), reverse=True)
    if not ranked:
        raise RuntimeError("No authorized working-set candidates")
    best_block = {}
    for key in ranked:
        path = snapshot.blocks[key].path
        if path not in best_block:
            best_block[path] = block_priority(key)

    def file_priority(path):
        score = best_block.get(path, 0) + match(words(path)) * 2 + min(12, match(vocabulary[path]))
        score += len(flags & vocabulary[path]) * 3 + (path in traceback_paths) * 15
        score += 3 * sum(option in paths[path].source for option in option_names)
        score += min(16, active_paths[path]) * 1.5
        return score, path

    file_rank = sorted(paths, key=file_priority, reverse=True)
    roots = file_rank[:3]
    linked = Counter()
    for path in roots:
        modules = re.findall(r"^\s*(?:from|import) (pylint(?:\.[a-zA-Z_][a-zA-Z_0-9]*)+)",
                             paths[path].source, flags=re.MULTILINE)
        for module in set(modules):
            stem = module.replace(".", "/")
            for dependency in (stem + ".py", stem + "/__init__.py"):
                if dependency in paths and dependency not in roots:
                    linked[dependency] += 1
    providers = sorted(linked, key=lambda p: (linked[p], file_priority(p)), reverse=True)
    budget = input_limit - estimate_tokens(issue) - estimate_tokens(public) - 3800
    chosen = []
    for path in dict.fromkeys([*requested, *roots, *providers, *file_rank]):
        if path not in requested and path not in linked and file_priority(path)[0] < file_priority(roots[0])[0] * .35:
            continue
        cost = estimate_tokens(snapshot.files[path].source) + 180
        if cost <= budget:
            chosen.append(path)
            budget -= cost
        if len(chosen) == 9:
            break
    others = [key for key in ranked if snapshot.blocks[key].path not in chosen]
    selected = [ranked[0]]
    symbol_budget = 2800
    for key in dict.fromkeys([*others, *ranked[1:]]):
        if key != selected[0]:
            cost = estimate_tokens(snapshot.blocks[key].source) + 140
            if cost <= symbol_budget:
                selected.append(key)
                symbol_budget -= cost
        if len(selected) == 6:
            break
    return tuple(selected), tuple(chosen)
