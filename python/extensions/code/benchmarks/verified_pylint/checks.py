"""Offline Python checks of the published issues, with held-back variations."""
from __future__ import annotations

import io
import json
import os
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def call_pylint(args):
    from pylint.lint import Run

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            Run(args)
        except SystemExit as exc:
            status = exc.code
        else:
            status = 0
    return status, out.getvalue(), err.getvalue()


def diagnostics(tmp, files, extra, enabled):
    config = tmp / "bench.rc"
    config.write_text("[MASTER]\n", encoding="utf-8")
    args = ["--rcfile=" + str(config), "--persistent=n", "--score=n", "--reports=n",
            "--output-format=json", "--disable=all", "--enable=" + enabled, *extra, *files]
    status, stdout, stderr = call_pylint(args)
    if status == 32 or not stdout.strip():
        raise AssertionError(f"pylint exited {status}: {stderr.strip()[-700:]}")
    return json.loads(stdout), status


def uml(tmp, phase):
    from pylint.pyreverse.main import Run

    cases = (
        ("a: str = None", "a", "str"),
        ("size: int = None", "size", "int"),
        ("notes: list = None", "notes", "list"),
    )
    parameter, member, type_name = cases[phase]
    path = tmp / "model.py"
    path.write_text(f"class Model:\n    def __init__(self, {parameter}):\n        self.{member} = {member}\n",
                    encoding="utf-8")
    args = ["-o", "dot", "-p", "Bench", str(path)]
    saved = sys.argv
    sys.argv = ["pyreverse", *args]
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            Run(args)
        except SystemExit as exc:
            assert exc.code in (0, None), f"pyreverse exited {exc.code}"
        finally:
            sys.argv = saved
    output = (tmp / "classes_Bench.dot").read_text(encoding="utf-8")
    assert re.search(rf"\b{member}\s*:\s*(?:Optional\[)?{type_name}\b", output), (
        f"Missing member type {member}: {output[:450]}"
    )


def type_comment(tmp, phase):
    samples = (
        "import abc\nfrom abc import ABC\n\nX = ...  # type: abc.ABC\nY = ...  # type: ABC\n",
        "import collections as cl\nimport itertools\n\nX = ...  # type: cl.deque\n",
        "import io as buffer\nimport math\n\nX = ...  # type: buffer.BytesIO\n",
    )
    path = tmp / "type_comments.py"
    path.write_text('"""Type-comment example."""\n' + samples[phase], encoding="utf-8")
    rows, _ = diagnostics(tmp, [str(path)], [], "unused-import")
    expected = ([], [3], [3])[phase]
    assert sorted(row["line"] for row in rows) == expected, [(row["line"], row["message"]) for row in rows]


def verbose(tmp, phase):
    path = tmp / "sample.py"
    path.write_text('"""Sample."""\nANSWER = 42\n', encoding="utf-8")
    if phase == 1:
        status, stdout, _ = call_pylint(["--help"])
        assert status == 0
        assert not re.search(r"--verbose\s+VERBOSE|-v\s+VERBOSE", stdout), "Verbose help still advertises a value"
        assert "--verbose" in stdout and "-v" in stdout
        return
    for args in (["-v"], ["-v", "--verbose"]) if phase == 2 else (["-v"],):
        rows, status = diagnostics(tmp, [str(path)], args, "unused-import")
        assert not rows and status == 0, (rows, status)


def recursive(tmp, phase):
    parent = tmp / "tree"
    ignored = parent / ("prefix/skip-zone" if phase == 2 else "excluded")
    nested = ignored / "nested"
    nested.mkdir(parents=True)
    (parent / "visible.py").write_text("import math\n", encoding="utf-8")
    (nested / "hidden_member.py").write_text("import uuid\n", encoding="utf-8")
    if phase == 2:
        second = parent / "second-zone"
        second.mkdir()
        (second / "also_hidden.py").write_text("import sys\n", encoding="utf-8")
    option = ("--ignore=excluded", "--ignore-patterns=^excluded$",
              "--ignore=skip-zone,second-zone")[phase]
    rows, _ = diagnostics(tmp, [str(parent)], ["--recursive=y", option], "unused-import")
    actual = sorted(Path(row["path"]).name for row in rows)
    assert actual == ["visible.py"], actual


def regex_list(tmp, phase):
    examples = (
        ("^(q{2,4})$", ("qqq", "kept"), {"qqq"}),
        ("^z{2,4}$,^blocked$", ("zzz", "blocked", "kept"), {"zzz", "blocked"}),
        ("^cat{2,3}$,^ox{1,2}$", ("cattt", "oxx", "kept"), {"cattt", "oxx"}),
    )
    pattern, variables, expected = examples[phase]
    path = tmp / "naming.py"
    path.write_text('"""Names."""\n' + ''.join(f"{name} = 1\n" for name in variables), encoding="utf-8")
    rows, _ = diagnostics(tmp, [str(path)], ["--bad-names-rgxs=" + pattern], "disallowed-name")
    actual = {variables[row["line"] - 2] for row in rows}
    assert actual == expected, sorted(actual)


CHECKS = {"4551": uml, "4604": type_comment, "6386": verbose, "6528": recursive, "8898": regex_list}

PUBLIC = {
    "4551": ("pyreverse on class Model with __init__(a: str = None) assigns self.a = a. DOT must retain the declared str type, optionally marked Optional.",
             "Repeat with self.size supplied by an int-annotated constructor argument whose default is None. Preserve ordinary inferred member types."),
    "4604": ("Run only unused-import for import abc and from abc import ABC, used solely in type comments abc.ABC and ABC. Expect no warning.",
             "An aliased module 'import collections as cl' is referenced only by '# type: cl.deque'. An unrelated itertools import must still get W0611."),
    "6386": ("pylint -v sample.py should be accepted as a flag, with no value required.",
             "The --help output must describe -v and --verbose without advertising a VERBOSE value."),
    "6528": ("Run --recursive=y --ignore=excluded on a directory with a visible Python file and an unused import in excluded/nested/hidden_member.py. Only the visible file should be checked.",
             "Repeating with --ignore-patterns=^excluded$ must prune the same nested directory and still check the visible file."),
    "8898": ("Use --bad-names-rgxs=^(q{2,4})$ on assignments to qqq and kept. Report only qqq without a regex error.",
             "Use --bad-names-rgxs=^z{2,4}$,^blocked$ with zzz, blocked, kept. Match zzz and blocked, keeping the actual comma between regexes as a delimiter."),
}


def main():
    tree, scratch, deps2, deps3 = map(Path, sys.argv[1:5])
    number, phases = sys.argv[5:7]
    stdlib = Path(os.__file__).parent
    readable = (tree, scratch, deps2, deps3, stdlib, Path(sys.base_prefix) / "DLLs")
    sys.path[:0] = [str(tree), *([str(deps3)] if number == "8898" else []), str(deps2)]
    os.environ["PYLINTHOME"] = str(scratch / "pylint-cache")
    os.chdir(scratch)

    # The trusted dependencies initialize Windows console and C helpers
    # before any code from the candidate tree is imported.
    import astroid
    import colorama
    import dill
    from platformdirs import windows

    # Resolve application folders using the evaluator's isolated environment.
    windows.get_win_folder = windows.get_win_folder_from_env_vars

    def under(raw, roots):
        if isinstance(raw, int):
            return True
        path = Path(os.fsdecode(raw)).resolve()
        return any(path.is_relative_to(base) for base in roots)

    def audit(event, args):
        if (event.startswith(("socket.", "subprocess.", "ctypes.", "winreg."))
                or event in {"os.system", "os.startfile", "os.fork", "os.posix_spawn", "os.link", "os.symlink"}):
            raise PermissionError(f"Offline check denied {event}")
        if event == "open":
            flags = args[2]
            writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            if not under(args[0], (scratch,) if writing else readable):
                raise PermissionError("Offline check denied file access")
        if event in {"os.mkdir", "os.rmdir", "os.remove", "os.chmod", "os.chdir", "os.utime"}:
            if not under(args[0], (scratch,)):
                raise PermissionError("Offline check denied filesystem change")
        if event == "os.rename" and any(not under(path, (scratch,)) for path in args[:2]):
            raise PermissionError("Offline check denied rename")

    sys.addaudithook(audit)
    frames = {}
    observed = {}
    calls = set()
    collect_calls = os.environ.get("BENCH_CALL_EDGES") == "1"

    def identify(frame):
        code = frame.f_code
        if code not in frames:
            path = Path(code.co_filename)
            if path.is_absolute() and path.is_relative_to(tree) and not code.co_name.startswith("<"):
                rel = path.relative_to(tree).as_posix()
                module = rel[:-3].replace("/", ".").removesuffix(".__init__")
                frames[code] = (f"{module}:{code.co_qualname}", rel)
            else:
                frames[code] = None
        return frames[code]

    def profile(frame, event, _arg):
        if event != "call":
            return
        source = identify(frame)
        if source is not None:
            observed[source[0]] = source[1]
            if collect_calls and frame.f_back is not None:
                caller = identify(frame.f_back)
                if caller:
                    calls.add((caller[0], source[0]))

    result = []
    for phase in map(int, phases.split(",")):
        run_dir = scratch / f"case-{phase}"
        run_dir.mkdir(exist_ok=True)
        os.chdir(run_dir)
        observed.clear()
        calls.clear()
        sys.setprofile(profile)
        try:
            CHECKS[number](run_dir, phase)
        except Exception as exc:
            row = {"passed": False, "observed": f"{type(exc).__name__}: {exc}"[-850:]}
        else:
            row = {"passed": True, "observed": "Passed"}
        finally:
            sys.setprofile(None)
        result.append(dict(row, phase=phase, symbols=list(observed.items())))
        if collect_calls:
            result[-1]["calls"] = sorted(calls)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
