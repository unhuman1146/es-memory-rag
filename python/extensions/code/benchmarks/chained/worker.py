"""Execute pure benchmark functions in a separate interpreter."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import ModuleType

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "divmod": divmod,
    "enumerate": enumerate, "float": float, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "max": max, "min": min, "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip,
    "AssertionError": AssertionError, "KeyError": KeyError, "TypeError": TypeError,
    "ValueError": ValueError,
}
SAFE_ATTRIBUTES = frozenset({
    "add", "append", "clear", "copy", "count", "discard", "extend", "get", "index",
    "items", "join", "keys", "lower", "pop", "remove", "setdefault", "sort", "split",
    "startswith", "strip", "endswith", "update", "upper", "values",
})


def checked_tree(path: str, text: str, modules: set[str]) -> ast.Module:
    tree = ast.parse(text, filename=path)
    for node in tree.body:
        doc = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        if not doc and not isinstance(node, (ast.FunctionDef, ast.ImportFrom)):
            raise ValueError("keep the module limited to definitions and fixture imports")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if (node not in tree.body or node.level != 0 or node.module not in modules
                    or any(a.name == "*" or a.name.startswith("_") or (a.asname or "").startswith("__")
                           for a in node.names)):
                raise ValueError("only direct imports from the fixture are allowed")
        elif isinstance(node, (ast.Import, ast.ClassDef, ast.Global, ast.Nonlocal)):
            raise ValueError("keep candidate edits in the pure-function fixture")
        elif isinstance(node, ast.Attribute) and node.attr not in SAFE_ATTRIBUTES:
            raise ValueError("attribute is outside the fixture's pure data operations")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("interpreter internals are outside the fixture")
        elif isinstance(node, ast.FunctionDef) and (node.name.startswith("__") or node.decorator_list):
            raise ValueError("decorated or interpreter-internal functions are outside the fixture")
    return tree


def _deny_os(event, _args):
    if (event in {"open", "os.system", "os.listdir", "os.scandir"}
            or event.startswith(("subprocess.", "socket.", "ctypes.", "winreg."))):
        raise PermissionError("fixture functions are limited to pure data")


def invoke(files: dict[str, str], cases: list[dict], *, trace_calls: bool = False) -> list[dict]:
    module_names = {Path(path).stem for path in files}
    compiled = {Path(path).stem: compile(checked_tree(path, code, module_names), path, "exec")
                for path, code in files.items()}
    loaded = {}
    loading = set()

    def allowed_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in compiled or name in loading:
            raise ImportError("fixture import is unavailable")
        if name not in loaded:
            module = ModuleType(name)
            module.__dict__["__builtins__"] = intrinsics
            loading.add(name)
            try:
                exec(compiled[name], module.__dict__)
                loaded[name] = module
            finally:
                loading.remove(name)
        return loaded[name]

    intrinsics = {**SAFE_BUILTINS, "__import__": allowed_import}
    sys.addaudithook(_deny_os)
    results = []
    for case in cases:
        executed = {}

        def profile(frame, event, _arg):
            code = frame.f_code
            if (event == "call" and code.co_filename in files
                    and all(part.isidentifier() for part in code.co_qualname.split("."))):
                executed.setdefault(f"{Path(code.co_filename).stem}:{code.co_qualname}", None)

        if trace_calls:
            sys.setprofile(profile)
        try:
            entry = allowed_import(case["entry"])
            value = entry.run(case["payload"])
            json.dumps(value)
            result = {"actual": value}
        except Exception as exc:
            result = {"error": type(exc).__name__}
        finally:
            if trace_calls:
                sys.setprofile(None)
        if trace_calls:
            result["executed"] = list(executed)
        results.append(result)
    return results


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    print(json.dumps(
        invoke(payload["files"], payload["calls"], trace_calls=payload.get("trace_calls", False)),
        ensure_ascii=False,
    ))
