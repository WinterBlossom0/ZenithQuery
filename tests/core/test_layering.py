"""AST-based layering/import-discipline test for src/diagnostic_rag/.

Validates: Requirements 14.1, 14.2, 14.3, 14.4, 14.5, 14.6

Walks every ``.py`` file under ``src/diagnostic_rag/`` and checks that every
``diagnostic_rag.*`` import target is allow-listed for the importing file's
layer. The single documented exception is ``core/container.py`` (the
composition root), which may import from every subpackage.

The rules encode Requirement 14 directly:
    * Services (Req 14.1) may import schemas, repositories, core, and every
      domain subpackage (provenance, retrieval, agents, hypothesis, session,
      corpus, inference).
    * The provenance layer may not import from ``api`` (Req 14.2).
    * Retrieval, agents, hypothesis, session, corpus, and inference may not
      import from ``api`` (Req 14.3).
    * Core modules other than ``container.py`` may only import within core
      (Req 14.4).
    * ``core/container.py`` is the composition root and is exempt.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from typing import Iterator

SRC_ROOT = Path(__file__).resolve().parent.parent.parent / "src" / "diagnostic_rag"
COMPOSITION_ROOT = SRC_ROOT / "core" / "container.py"


# ─── Allow-lists per layer ───────────────────────────────────────────────────
# Each entry lists the absolute ``diagnostic_rag.*`` package roots the layer
# is permitted to import from.  Any ``diagnostic_rag`` import not covered by
# the layer's allow-list is a violation.

# Domain subpackages may import each other (they are peers in the domain
# layer) plus ``core`` infrastructure, but never the adapter layer.
_DOMAIN_ALLOW: set[str] = {
    "diagnostic_rag.core",
    "diagnostic_rag.provenance",
    "diagnostic_rag.retrieval",
    "diagnostic_rag.agents",
    "diagnostic_rag.hypothesis",
    "diagnostic_rag.session",
    "diagnostic_rag.corpus",
    "diagnostic_rag.inference",
    "diagnostic_rag.quantization",
}

LAYER_ALLOW_LIST: dict[str, set[str]] = {
    # Adapters: the FastAPI server translates HTTP into service calls.
    "api": {
        "diagnostic_rag.api",
        "diagnostic_rag.api.schemas",
        "diagnostic_rag.api.services",
        "diagnostic_rag.api.repositories",
        "diagnostic_rag.core",
    },
    # Pydantic schema modules are pure data; the only cross-package reference
    # is the attributor registry used to keep field ordering in sync.
    "api/schemas": {
        "diagnostic_rag.api.schemas",
        "diagnostic_rag.provenance._registry",
    },
    # Repositories own state and may reuse schema models for typed records.
    "api/repositories": {
        "diagnostic_rag",
        "diagnostic_rag.api.repositories",
        "diagnostic_rag.api.schemas",
    },
    # Services: Req 14.1 — schemas, repositories, core, and every domain
    # subpackage.
    "api/services": {
        "diagnostic_rag.api.services",
        "diagnostic_rag.api.schemas",
        "diagnostic_rag.api.repositories",
        *_DOMAIN_ALLOW,
    },
    # Domain subpackages — Req 14.2 / 14.3: may import each other and core
    # but never the adapter layer.
    "provenance": _DOMAIN_ALLOW,
    "retrieval": _DOMAIN_ALLOW,
    "agents": _DOMAIN_ALLOW,
    "hypothesis": _DOMAIN_ALLOW,
    "session": _DOMAIN_ALLOW,
    "corpus": _DOMAIN_ALLOW,
    "inference": _DOMAIN_ALLOW,
    "quantization": _DOMAIN_ALLOW,
    # Core modules (other than container.py): Req 14.4.
    "core": {
        "diagnostic_rag.core",
    },
}


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _iter_py_files() -> Iterator[Path]:
    """Yield every ``.py`` file under ``src/diagnostic_rag/`` (skips __pycache__)."""
    return (p for p in SRC_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


def _layer_of(path: Path) -> str | None:
    """Map a source file path to its layer name.

    Returns ``None`` for paths that are not subject to the layering check
    (scripts, evaluation, and the package root ``__init__`` module).

    Args:
        path: Absolute path to a source file under ``SRC_ROOT``.

    Returns:
        The layer name (matching a key of ``LAYER_ALLOW_LIST``), or ``None``
        when the file is exempt.
    """
    try:
        rel = path.relative_to(SRC_ROOT)
    except ValueError:
        return None

    parts = rel.parts

    # Package root __init__.py — not subject to layering.
    if len(parts) == 1:
        return None

    top = parts[0]

    # Exempt subpackages (not part of the production tier).
    if top in {"scripts", "evaluation"}:
        return None

    # api/* distinguishes schemas, services, repositories; anything else in
    # api/ is the adapter tier (api/server.py, api/__init__.py).
    if top == "api":
        if len(parts) >= 2:
            sub = parts[1]
            if sub == "schemas":
                return "api/schemas"
            if sub == "services":
                return "api/services"
            if sub == "repositories":
                return "api/repositories"
        return "api"

    return top if top in LAYER_ALLOW_LIST else None


def _resolve_relative(path: Path, node: ast.ImportFrom) -> str | None:
    """Resolve a relative ``from ..x.y import Z`` to an absolute dotted name.

    Args:
        path: Path of the importing file (absolute).
        node: The ``ast.ImportFrom`` node with ``level >= 1``.

    Returns:
        Dotted name like ``"diagnostic_rag.retrieval.knowledge_retriever"``,
        or ``None`` if resolution fails.
    """
    try:
        rel = path.relative_to(SRC_ROOT)
    except ValueError:
        return None

    # Starting from the importing module's own package, one dot keeps us in
    # the same package; each extra dot walks one level up.
    package_parts = ["diagnostic_rag", *rel.parts[:-1]]

    level = node.level
    if level < 1:
        return node.module

    if level > len(package_parts):
        return None

    base_parts = package_parts[: len(package_parts) - (level - 1)]
    if node.module:
        base_parts.extend(node.module.split("."))
    return ".".join(base_parts)


def _is_allowed_import(layer: str, target: str) -> bool:
    """Return True iff ``target`` is allow-listed for ``layer``."""
    allow = LAYER_ALLOW_LIST.get(layer, set())
    return any(
        target == pkg or target.startswith(pkg + ".")
        for pkg in allow
    )


# ─── LayeringTest ────────────────────────────────────────────────────────────


class LayeringTest(unittest.TestCase):
    """Req 14.5: every Import/ImportFrom must satisfy the layer allow-list."""

    def test_imports_respect_layering(self) -> None:
        """Walk every ``.py`` and verify each ``diagnostic_rag.*`` import."""
        violations: list[str] = []

        for path in _iter_py_files():
            # Composition-root exemption (Req 14.4)
            if path.resolve() == COMPOSITION_ROOT.resolve():
                continue

            layer = _layer_of(path)
            if layer is None:
                continue
            if layer not in LAYER_ALLOW_LIST:
                continue

            tree = ast.parse(path.read_text(encoding="utf-8"))
            rel = path.relative_to(SRC_ROOT)

            for node in ast.walk(tree):
                targets: list[tuple[str, int]] = []

                if isinstance(node, ast.Import):
                    targets = [(a.name, node.lineno) for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level and node.level > 0:
                        resolved = _resolve_relative(path, node)
                        if resolved:
                            targets = [(resolved, node.lineno)]
                    elif node.module:
                        targets = [(node.module, node.lineno)]

                for module, lineno in targets:
                    if not module.startswith("diagnostic_rag"):
                        # stdlib or 3rd-party — always allowed.
                        continue
                    if not _is_allowed_import(layer, module):
                        violations.append(
                            f"{rel}:{lineno}: "
                            f"{layer} may not import {module}"
                        )

        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
