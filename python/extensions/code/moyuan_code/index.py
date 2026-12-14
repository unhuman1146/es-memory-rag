"""Index authorized Python files from their current Git worktree bytes."""
from __future__ import annotations

import ast
import hashlib
import io
import json
import stat
import subprocess
import tokenize
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable


class WorkspaceError(RuntimeError):
    pass


class Detail(IntEnum):
    INDEX = 0
    CONTRACT = 1
    LOGIC = 2
    SOURCE = 3


@dataclass(frozen=True)
class Dependency:
    caller: str
    provider: str
    reason: str


@dataclass(frozen=True)
class Block:
    id: str
    path: str
    start: int
    end: int
    sha256: str
    contract: str
    logic: str
    source: str

    def render(self, level: Detail) -> dict:
        data = {
            "id": self.id, "path": self.path, "lines": [self.start, self.end],
            "sha256": self.sha256, "level": f"L{level.value}",
        }
        if level >= Detail.CONTRACT:
            data["contract"] = self.contract
        if level == Detail.LOGIC:
            data["logic"] = self.logic
        if level == Detail.SOURCE:
            data["source"] = self.source
        return data


@dataclass(frozen=True)
class SourceFile:
    path: str
    source: str
    sha256: str
    line_count: int

    @property
    def id(self) -> str:
        return f"file/{self.path}"

    def render(self) -> dict:
        return {
            "id": self.id, "path": self.path, "level": "L3", "kind": "file",
            "lines": [1, self.line_count], "sha256": self.sha256, "source": self.source,
        }


@dataclass(frozen=True)
class Snapshot:
    revision: str
    head: str
    blocks: dict[str, Block]
    dependencies: tuple[Dependency, ...]
    files: dict[str, SourceFile] = field(default_factory=dict)


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def fingerprint(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _relative_path(raw: str) -> PurePosixPath:
    path = PurePosixPath(raw)
    if (path.is_absolute() or not path.parts or path.as_posix() != raw
            or any(part in (".", "..", ".git") or ":" in part or "\\" in part
                   for part in path.parts)
            or path.suffix != ".py"):
        raise ValueError("index paths must be repository-relative Python files")
    return path


def _contract(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(item) for item in (*node.bases, *node.keywords)]
        inherits = f"({', '.join(bases)})" if bases else ""
        return f"class {node.name}{inherits}:"
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({ast.unparse(node.args)}){returns}:"


def _parse(path: PurePosixPath, data: bytes) -> tuple[dict[str, Block], SourceFile]:
    name = path.as_posix()
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    source = data.decode(encoding)
    tree = ast.parse(source, filename=name)
    lines = io.StringIO(source, newline="").readlines()
    module = ".".join(path.with_suffix("").parts).removesuffix(".__init__")
    blocks = {}

    def extract(nodes, prefix=""):
        overloads: dict[str, int] = {}
        for node in nodes:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            qualified = prefix + node.name
            for decorator in node.decorator_list:
                if ((isinstance(decorator, ast.Name) and decorator.id == "overload")
                        or (isinstance(decorator, ast.Attribute) and decorator.attr == "overload")):
                    overloads[node.name] = overloads.get(node.name, 0) + 1
                    qualified += f"@overload[{overloads[node.name]}]"
                    break
                if (isinstance(decorator, ast.Attribute) and isinstance(decorator.value, ast.Name)
                        and decorator.value.id == node.name and decorator.attr in {"getter", "setter", "deleter"}):
                    qualified += f"@{decorator.attr}"
                    break
            block_id = f"{module}:{qualified}"
            if block_id in blocks:
                raise WorkspaceError(f"ambiguous symbol {block_id}")
            start = min([node.lineno, *(item.lineno for item in node.decorator_list)])
            end = node.end_lineno
            raw = "".join(lines[start - 1:end])
            statements = ", ".join(type(item).__name__ for item in node.body[:12])
            doc = (ast.get_docstring(node) or "").splitlines()
            logic = "Top-level statements: " + statements
            if doc:
                logic = doc[0] + "\n" + logic
            blocks[block_id] = Block(
                block_id, name, start, end, fingerprint(raw.encode("utf-8")),
                _contract(node), logic, raw,
            )
            if isinstance(node, ast.ClassDef):
                extract(node.body, qualified + ".")

    extract(tree.body)
    return blocks, SourceFile(name, source, fingerprint(source.encode("utf-8")), len(lines))


class Workspace:
    """One local checkout and an explicit, caller-authorized Python file list."""

    def __init__(
        self, root: Path, paths: Iterable[str], *,
        can_read: Callable[[str], bool], dependencies: Iterable[Dependency] = (),
    ):
        self.root = root.resolve(strict=True)
        self.paths = tuple(sorted({_relative_path(path) for path in paths}))
        if not self.paths or not callable(can_read):
            raise ValueError("authorize at least one path and supply a path access check")
        self.can_read = can_read
        self.dependencies = tuple(dependencies)
        actual_root = Path(self._git("rev-parse", "--show-toplevel")).resolve()
        if actual_root != self.root:
            raise WorkspaceError("expected the root of a Git worktree")
        self._parsed: dict[str, tuple[str, dict[str, Block], SourceFile]] = {}

    def _git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(self.root), *args],
            capture_output=True, encoding="utf-8", timeout=10,
        )
        if result.returncode:
            raise WorkspaceError(f"Git could not establish worktree identity: {args[0]}")
        return result.stdout.strip()

    def _read(self, path: PurePosixPath) -> bytes | None:
        location = self.root
        try:
            for part in path.parts:
                location /= part
                info = location.lstat()
                reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                if stat.S_ISLNK(info.st_mode) or reparse:
                    raise WorkspaceError(f"linked source path: {path}")
            if not stat.S_ISREG(info.st_mode):
                raise WorkspaceError(f"expected a regular source file: {path}")
            with location.open("rb") as handle:
                data = handle.read(1_048_577)
        except FileNotFoundError:
            return None
        if len(data) > 1_048_576:
            raise WorkspaceError(f"source exceeds 1 MiB prototype limit: {path}")
        return data

    def _sample(self) -> tuple[str, str, list[tuple[PurePosixPath, str, bytes]]]:
        head = self._git("rev-parse", "--verify", "HEAD")
        files = []
        for path in self.paths:
            name = path.as_posix()
            if not self.can_read(name):
                continue
            data = self._read(path)
            if data is not None and self.can_read(name):
                files.append((path, fingerprint(data), data))
        revision = fingerprint(json_text([head, [(str(p), h) for p, h, _ in files]]).encode())
        return revision, head, files

    def revision(self) -> str:
        return self._sample()[0]

    def snapshot(self) -> Snapshot:
        revision, head, files = self._sample()
        blocks = {}
        source_files = {}
        current = {}
        for path, digest, data in files:
            name = path.as_posix()
            cached = self._parsed.get(name)
            if cached and cached[0] == digest:
                _, parsed, source_file = cached
            else:
                try:
                    parsed, source_file = _parse(path, data)
                except (SyntaxError, UnicodeError, LookupError) as exc:
                    raise WorkspaceError(f"cannot parse current source: {name}") from exc
            if blocks.keys() & parsed.keys():
                raise WorkspaceError(f"duplicate canonical module symbol: {name}")
            current[name] = (digest, parsed, source_file)
            source_files[name] = source_file
            blocks.update(parsed)
        self._parsed = current
        return Snapshot(revision, head, blocks, self.dependencies, source_files)
