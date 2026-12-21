"""Static guardrail: decision-time code must not name post-event fields or labels.

Run: python scripts/audit_preauth_contract.py --contract v2 --strict   (or: make audit-contract)

Two contracts, one report format:

* ``v2`` (the release gate, run in CI): everything reachable from the ``/v2/*`` route
  handlers in ``api.py``, plus every definition in the pre-authorisation modules. Calls are
  followed across modules, so a v2 rule that borrows a v1 balance helper is found, and each
  finding carries the call path that reaches it.
* ``v1`` (default; informational): the retrospective scoring modules, which read
  post-transaction balances by design. ``--strict`` is expected to fail here.

Exit status: 0 with a JSON report; 1 with ``--strict`` when there are findings; 2 when the
audit cannot run (for example no ``/v2`` route found), so a rename cannot make it pass
vacuously. The source is parsed, never imported or executed.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

FORBIDDEN = frozenset({"newbalanceOrig", "newbalanceDest", "isFraud", "isFlaggedFraud"})
#: v2 also rejects the destination's balance: it belongs to another institution.
V2_FORBIDDEN = FORBIDDEN | {"oldbalanceDest"}
TARGETS = ("features.py", "rules.py", "scoring.py")
#: Modules that *are* the v2 contract: scanned whole, whether or not a route reaches them.
V2_MODULES = ("preauth", "preauth_rules")
V2_ROUTE_PREFIX = "/v2/"
#: The one place v2 may name the fields: the list of what it forbids.
DENY_LIST = "FORBIDDEN_POST_EVENT_FIELDS"
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "fraud_engine"

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


class AuditError(RuntimeError):
    """The audit could not establish what to scan; never reported as a pass."""


def _findings_in(
    node: ast.AST, filename: str, forbidden: frozenset[str]
) -> list[dict[str, object]]:
    """Every place ``node`` names a forbidden field, whatever the access style."""
    found: set[tuple[int, str]] = set()
    for child in ast.walk(node):
        name: object = None
        if isinstance(child, ast.Constant):  # txn["x"], txn.get("x"), getattr(txn, "x"), ("x",)
            name = child.value
        elif isinstance(child, ast.Attribute):  # txn.x
            name = child.attr
        elif isinstance(child, ast.keyword):  # Transaction(x=...)
            name = child.arg
        elif isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
            name = child.target.id  # a declared model field, "x: float"
        if isinstance(name, str) and name in forbidden:
            found.add((getattr(child, "lineno", 0), name))
    return [{"file": filename, "line": line, "field": name} for line, name in sorted(found)]


def inspect_source(
    source: str, filename: str, forbidden: frozenset[str] = FORBIDDEN
) -> list[dict[str, object]]:
    """Locate references to unavailable fields in one file; no imports or execution."""
    return _findings_in(ast.parse(source, filename=filename), filename, forbidden)


@dataclass
class _Module:
    """The definitions and package-internal imports of one source file."""

    name: str
    filename: str
    tree: ast.Module
    definitions: dict[str, ast.AST] = field(default_factory=dict)
    imports: dict[str, tuple[str, str | None]] = field(default_factory=dict)


def _top_level(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Module-level statements, including those under ``if`` / ``try``."""
    for statement in body:
        if isinstance(statement, ast.If):
            yield from _top_level([*statement.body, *statement.orelse])
        elif isinstance(statement, ast.Try):
            handlers = [inner for handler in statement.handlers for inner in handler.body]
            yield from _top_level(
                [*statement.body, *handlers, *statement.orelse, *statement.finalbody]
            )
        else:
            yield statement


def _load_module(path: Path, root: Path) -> _Module:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module = _Module(path.stem, path.relative_to(root).as_posix(), tree)
    for statement in _top_level(tree.body):
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module.definitions[statement.name] = statement
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        module.definitions[name.id] = statement
    for node in ast.walk(tree):
        # Helpers nested in a function (create_app's closures), never shadowing a top-level name.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(node):
                if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    module.definitions.setdefault(inner.name, inner)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == PACKAGE:
                    raise AuditError(
                        f"{module.filename}: use 'from . import x', not 'import {alias.name}'; "
                        "dotted package access cannot be followed"
                    )
        elif isinstance(node, ast.ImportFrom):
            source = node.module or ""
            if node.level == 0:
                if source != PACKAGE and not source.startswith(f"{PACKAGE}."):
                    continue
                source = source.removeprefix(PACKAGE).removeprefix(".")
            for alias in node.names:
                if alias.name == "*":
                    raise AuditError(f"{module.filename}: star import cannot be audited")
                # "from . import rules" binds a module; "from .rules import f" binds a name.
                target_ref = (source, alias.name) if source else (alias.name, None)
                module.imports[alias.asname or alias.name] = target_ref
    return module


def _references(node: ast.AST, *, handler: bool) -> Iterator[ast.Name | ast.Attribute]:
    """Names and attributes ``node`` uses at run time.

    Function annotations are skipped (``eng: RiskEngine`` does not run v1 code) except for
    a route ``handler``'s own parameters, where the annotation *is* the request schema. Its
    decorator is skipped instead: ``@app.post`` would lead back to every other route.
    Class-level annotations are kept: they declare nested request models.
    """
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        arguments = node.args
        if handler:
            for argument in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]:
                if argument.annotation is not None:
                    yield from _references(argument.annotation, handler=False)
        defaults = [default for default in arguments.kw_defaults if default is not None]
        children: list[ast.AST] = [*arguments.defaults, *defaults]
        if not handler:
            children.extend(node.decorator_list)
        for statement in node.body:
            if isinstance(statement, ast.AnnAssign):
                children.extend(part for part in (statement.target, statement.value) if part)
            else:
                children.append(statement)
    else:
        if isinstance(node, (ast.Name, ast.Attribute)):
            yield node
        children = list(ast.iter_child_nodes(node))
    for child in children:
        yield from _references(child, handler=False)


def _route_handlers(tree: ast.Module) -> list[FunctionNode]:
    """Functions registered on a ``/v2/...`` route, e.g. ``@app.post("/v2/score")``."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(
            isinstance(decorator, ast.Call)
            and any(
                isinstance(argument, ast.Constant)
                and isinstance(argument.value, str)
                and argument.value.startswith(V2_ROUTE_PREFIX)
                for argument in [*decorator.args, *(k.value for k in decorator.keywords)]
            )
            for decorator in node.decorator_list
        )
    ]


def audit_v2(root: Path = ROOT) -> dict[str, object]:
    """Audit everything the ``/v2`` routes can reach, plus the pre-authorisation modules."""
    package = root / "src" / PACKAGE
    modules = {path.stem: _load_module(path, root) for path in sorted(package.glob("*.py"))}
    missing = [name for name in ("api", *V2_MODULES) if name not in modules]
    if missing:
        raise AuditError(f"module(s) not found in {PACKAGE}: {', '.join(missing)}")
    handlers = _route_handlers(modules["api"].tree)
    if not handlers:
        raise AuditError(f"no {V2_ROUTE_PREFIX}* route handler found in api.py")

    # Receivers are not typed, so obj.method() is matched to every method of that name in
    # the package: it errs towards scanning too much. Constructors are reached by class name.
    methods: dict[str, list[tuple[_Module, ast.AST]]] = defaultdict(list)
    for module in modules.values():
        for definition in module.definitions.values():
            if isinstance(definition, ast.ClassDef):
                for member in definition.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods[member.name].append((module, member))

    queue: deque[tuple[_Module, str, ast.AST, tuple[str, ...]]] = deque()
    seen: set[int] = set()
    scanned: set[str] = set()

    def visit(module: _Module, name: str, node: ast.AST, path: tuple[str, ...]) -> None:
        if id(node) not in seen:
            seen.add(id(node))
            queue.append((module, name, node, (*path, f"{module.name}.{name}")))

    def visit_name(module: _Module, name: str, path: tuple[str, ...]) -> None:
        if name in module.definitions:
            visit(module, name, module.definitions[name], path)
        elif name in module.imports:
            source, original = module.imports[name]
            if original is not None and source in modules and source != module.name:
                visit_name(modules[source], original, path)

    for handler in handlers:
        visit(modules["api"], handler.name, handler, ())
    for module_name in V2_MODULES:
        for name, node in modules[module_name].definitions.items():
            visit(modules[module_name], name, node, ())

    findings: list[dict[str, object]] = []
    while queue:
        module, name, node, path = queue.popleft()
        scanned.add(path[-1])
        if not (module.name in V2_MODULES and name == DENY_LIST):
            findings.extend(
                {**finding, "via": " -> ".join(path)}
                for finding in _findings_in(node, module.filename, V2_FORBIDDEN)
            )
        for reference in _references(node, handler=node in handlers):
            if isinstance(reference, ast.Name):
                visit_name(module, reference.id, path)
                continue
            if isinstance(reference.value, ast.Name):
                source, original = module.imports.get(reference.value.id, ("", None))
                if original is None and source in modules:  # rules.evaluate_rules
                    visit_name(modules[source], reference.attr, path)
            if reference.attr.startswith("__"):  # super().__init__ would match every class
                continue
            for owner, method in methods.get(reference.attr, []):
                visit(owner, reference.attr, method, path)
    findings.sort(key=lambda item: (str(item["file"]), int(str(item["line"])), str(item["field"])))
    return {
        "contract": "pre-authorisation",
        "target": "v2",
        "status": "fail" if findings else "pass",
        "entry_points": sorted(f"api.{handler.name}" for handler in handlers),
        "forbidden_fields": sorted(V2_FORBIDDEN),
        "scanned": sorted(scanned),
        "findings": findings,
        "note": "Static audit of named fields; not proof of point-in-time correctness.",
    }


def audit(root: Path = ROOT) -> dict[str, object]:
    """Audit the retrospective v1 scoring modules, file by file."""
    findings: list[dict[str, object]] = []
    for filename in TARGETS:
        path = root / "src" / PACKAGE / filename
        findings.extend(
            inspect_source(path.read_text(encoding="utf-8"), path.relative_to(root).as_posix())
        )
    return {
        "contract": "pre-authorisation",
        "target": "v1",
        "status": "fail" if findings else "pass",
        "findings": findings,
        "note": "Static audit of named fields; not proof of point-in-time correctness.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--contract",
        choices=("v1", "v2"),
        default="v1",
        help="which scoring path to audit (default: %(default)s)",
    )
    parser.add_argument("--strict", action="store_true", help="exit 1 if forbidden fields are used")
    args = parser.parse_args(argv)
    try:
        report = audit_v2() if args.contract == "v2" else audit()
    except (AuditError, OSError, SyntaxError) as exc:
        print(f"contract audit failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return int(args.strict and report["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
