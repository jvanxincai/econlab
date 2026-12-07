"""Static pre-flight checks on generated scripts.

Cheap and deterministic: catching a banned import or a missing ``emit_estimate``
before spawning a 30s interpreter run is the highest-leverage optimisation in the
whole repair loop.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

BANNED_MODULES = {
    "subprocess",
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "ctypes",
    "ftplib",
    "telnetlib",
    "multiprocessing",
    "importlib",
    "shutil",
    "pickle",
    "yaml",
}

ALLOWED_MODULES = {
    "pandas",
    "numpy",
    "scipy",
    "statsmodels",
    "pyfixest",
    "rdrobust",
    "rddensity",
    "linearmodels",
    "matplotlib",
    "math",
    "json",
    "os",
    "sys",
    "pathlib",
    "itertools",
    "collections",
    "warnings",
    "time",
    "datetime",
    "typing",
    "econlab",
    "dataclasses",
}

BANNED_CALL_NAMES = {"exec", "eval", "compile", "__import__"}
BANNED_ATTR_CALLS = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "remove"),
    ("os", "unlink"),
    ("os", "rmdir"),
}


@dataclass
class Issue:
    code: str
    message: str
    lineno: int = 0
    severity: str = "hard"

    def render(self) -> str:
        return f"[{self.severity}:{self.code}] line {self.lineno}: {self.message}"


def _top_from_import(node: ast.AST) -> list[str]:
    mods: list[str] = []
    if isinstance(node, ast.Import):
        mods = [a.name for a in node.names]
    elif isinstance(node, ast.ImportFrom):
        mods = [node.module or ""]
    return [m.split(".")[0] for m in mods if m]


def check_source(source: str, *, require_emit: bool = True) -> list[Issue]:
    """Return every static problem found. Empty list means the script may run."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [Issue("SYNTAX", f"{exc.msg}", exc.lineno or 0)]

    issues: list[Issue] = []
    has_emit = False

    for node in ast.walk(tree):
        for top in _top_from_import(node):
            if top in BANNED_MODULES:
                issues.append(
                    Issue("BANNED_IMPORT", f"import of '{top}' is not allowed in analysis scripts", node.lineno)
                )
            elif top and top not in ALLOWED_MODULES:
                issues.append(
                    Issue(
                        "IMPORT_NOT_ALLOWED",
                        f"'{top}' is outside the analysis allow-list; rewrite without it",
                        node.lineno,
                        severity="soft",
                    )
                )

        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in BANNED_CALL_NAMES:
                issues.append(Issue("BANNED_CALL", f"{func.id}() is not allowed", node.lineno))
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if (func.value.id, func.attr) in BANNED_ATTR_CALLS:
                    issues.append(
                        Issue("BANNED_CALL", f"{func.value.id}.{func.attr}() is not allowed", node.lineno)
                    )
            if isinstance(func, ast.Name) and func.id in {"emit_estimate", "emit_table"}:
                has_emit = True
            if isinstance(func, ast.Attribute) and func.attr in {"emit_estimate", "emit_table"}:
                has_emit = True

            # writing outside outputs/ is treated as touching the input fixture
            if isinstance(func, ast.Name) and func.id == "open" and len(node.args) >= 2:
                mode = node.args[1]
                if isinstance(mode, ast.Constant) and isinstance(mode.value, str) and set(mode.value) & set("wa+"):
                    target = node.args[0]
                    literal = getattr(target, "value", "") if isinstance(target, ast.Constant) else ""
                    if isinstance(literal, str) and literal and "outputs" not in literal.replace("\\", "/"):
                        issues.append(
                            Issue(
                                "WRITE_OUTSIDE_OUTPUTS",
                                f"writes to '{literal}'; only outputs/ may be written",
                                node.lineno,
                                severity="soft",
                            )
                        )

        # hardcoding the sample size defeats the N-vs-funnel gate
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.lower() == "n" and isinstance(node.value.value, int):
                    issues.append(
                        Issue(
                            "HARDCODED_N",
                            "N must come from the data, not a literal",
                            node.lineno,
                            severity="soft",
                        )
                    )

    if require_emit and not has_emit:
        issues.append(
            Issue(
                "NO_EMIT",
                "script never calls emit_estimate()/emit_table(); results cannot be traced",
                0,
            )
        )
    return issues


def has_blocking(issues: list[Issue]) -> bool:
    return any(i.severity == "hard" for i in issues)
