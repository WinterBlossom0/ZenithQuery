"""AST-based strict-mode invariant tests for src/diagnostic_rag/.

Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6,
11.1, 11.3

Two AST walks enforce the no-fallback invariant across the entire
`src/diagnostic_rag/` tree:

1. ``StrictModeInvariantTest`` asserts every ``ast.Try`` has at least one
   handler that re-raises, calls ``sys.exit``, or raises ``HTTPException``.
2. ``FallbackPatternTest`` flags five forbidden source patterns that would
   silently degrade a clinical field.

A ``try/finally`` block without any ``except`` clause is allowed (used for
resource cleanup).
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from typing import Iterator

# ─── Module-level shared constants ───────────────────────────────────────────

SRC_ROOT = Path(__file__).resolve().parent.parent.parent / "src" / "diagnostic_rag"

#: The canonical Clinical_Field set (design §2.1). Used by both AST walks.
CLINICAL_FIELDS: frozenset[str] = frozenset({
    "answer",
    "route",
    "hypotheses",
    "suspected",
    "dangerous_mimic",
    "evidence",
    "knowledge_base",
    "verification",
    "factoid_level",
    "grounding_rate",
    "factoid_count",
    "summary_confidence",
    "explainability",
    "shapley",
    "integrated_evidence",
    "nnls_decomposition",
    "token_occlusion",
    "paraphrase_stability",
    "symptom_importance",
    "contrastive_alignment",
    "evidence_consensus",
    "perturbation",
    "source_attribution",
    "counterfactual_retrieval",
})


def _iter_py_files() -> Iterator[Path]:
    """Yield every ``.py`` file under ``src/diagnostic_rag/`` (skips __pycache__).

    Yields:
        Paths to Python source files, skipping any path component
        named ``__pycache__``.
    """
    return (p for p in SRC_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


# ─── AST helpers (shared by both tests) ──────────────────────────────────────


def _get_called_name(call: ast.Call) -> str:
    """Return the dotted name of a call's func (``sys.exit``, ``HTTPException``).

    Args:
        call: The ``ast.Call`` node.

    Returns:
        ``"X.Y"`` for ``ast.Attribute`` calls, ``"Y"`` for ``ast.Name``
        calls, or ``""`` if the func shape is unknown.
    """
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        parts: list[str] = []
        cur: ast.expr = call.func
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _handler_type_is_exception(h: ast.ExceptHandler) -> bool:
    """Return True iff the handler's type annotation is exactly ``Exception``.

    Args:
        h: The ``ast.ExceptHandler`` node.

    Returns:
        True when the handler catches ``Exception`` specifically (not a
        subclass or tuple), False otherwise.
    """
    if isinstance(h.type, ast.Name):
        return h.type.id == "Exception"
    return False


def _is_empty_literal(node: ast.AST | None) -> bool:
    """Return True iff ``node`` is one of the empty literals we consider a fallback.

    Recognized literals: ``None``, ``""``, ``0``, ``[]``, ``{}``.

    Args:
        node: The AST node to inspect, or None.

    Returns:
        True if the node is a recognised empty literal.
    """
    if node is None:
        return False
    if isinstance(node, ast.Constant) and node.value in (None, "", 0):
        return True
    if isinstance(node, ast.List) and not node.elts:
        return True
    if isinstance(node, ast.Dict) and not node.keys:
        return True
    return False


def _assign_target_names(targets: list[ast.expr]) -> set[str]:
    """Return the set of simple names on the LHS of an assignment.

    Handles plain names, attribute access targets, and constant-string
    subscript targets (``d["key"] = ...``).

    Args:
        targets: The list of LHS expressions (from ``ast.Assign.targets``).

    Returns:
        The set of identifier strings referenced by the LHS.
    """
    names: set[str] = set()
    for tgt in targets:
        if isinstance(tgt, ast.Name):
            names.add(tgt.id)
        if isinstance(tgt, ast.Attribute):
            names.add(tgt.attr)
        if isinstance(tgt, ast.Subscript) and isinstance(tgt.slice, ast.Constant):
            if isinstance(tgt.slice.value, str):
                names.add(tgt.slice.value)
    return names


# ─── StrictModeInvariantTest ─────────────────────────────────────────────────


class StrictModeInvariantTest(unittest.TestCase):
    """Req 2.1, 2.2: every try/except must re-raise, sys.exit, or raise HTTPException."""

    def test_every_try_has_terminating_handler(self) -> None:
        """Walk every ``ast.Try`` and assert at least one handler terminates."""
        violations: list[str] = []
        for path in _iter_py_files():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Try):
                    continue
                if not node.handlers:
                    # try/finally without except is allowed (resource cleanup)
                    continue
                if not any(self._handler_terminates(h) for h in node.handlers):
                    violations.append(
                        f"{path.relative_to(SRC_ROOT)}:{node.lineno}: "
                        f"no handler re-raises, sys.exits, or raises HTTPException"
                    )
        self.assertEqual(violations, [], "\n".join(violations))

    @staticmethod
    def _handler_terminates(handler: ast.ExceptHandler) -> bool:
        """Return True iff the handler body provably terminates abnormally.

        A handler terminates when its body (anywhere reachable via
        ``ast.walk``) contains: any ``ast.Raise`` node, or a ``Call`` to
        ``sys.exit`` / ``exit`` / ``SystemExit``.
        """
        for stmt in ast.walk(handler):
            if isinstance(stmt, ast.Raise):
                # Bare `raise`, `raise X`, or `raise X from exc` — all count.
                return True
            if isinstance(stmt, ast.Call):
                name = _get_called_name(stmt)
                if name in {"sys.exit", "exit", "SystemExit"}:
                    return True
        return False


# ─── FallbackPatternTest ─────────────────────────────────────────────────────


class FallbackPatternTest(unittest.TestCase):
    """Req 2.3, 2.4: no silent fallback patterns in src/diagnostic_rag/."""

    def test_no_fallback_patterns(self) -> None:
        """Walk every ``.py`` and flag five forbidden source patterns."""
        violations: list[str] = []
        for path in _iter_py_files():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            rel = path.relative_to(SRC_ROOT)

            for node in ast.walk(tree):
                # Pattern 1: bare `except:`
                if isinstance(node, ast.ExceptHandler) and node.type is None:
                    violations.append(f"{rel}:{node.lineno}: bare except")

                # Patterns 2–3: except Exception: pass | return <empty literal>
                if (
                    isinstance(node, ast.ExceptHandler)
                    and _handler_type_is_exception(node)
                    and len(node.body) == 1
                ):
                    stmt = node.body[0]
                    if isinstance(stmt, ast.Pass):
                        violations.append(
                            f"{rel}:{node.lineno}: except Exception: pass"
                        )
                    if (
                        isinstance(stmt, ast.Return)
                        and _is_empty_literal(stmt.value)
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: "
                            f"except Exception: return <empty literal>"
                        )

                # Pattern 4: `LHS = ... or <empty>` where LHS ∈ CLINICAL_FIELDS
                if isinstance(node, ast.Assign):
                    lhs_names = _assign_target_names(node.targets)
                    clinical = lhs_names & CLINICAL_FIELDS
                    if clinical:
                        if (
                            isinstance(node.value, ast.BoolOp)
                            and isinstance(node.value.op, ast.Or)
                            and any(_is_empty_literal(v) for v in node.value.values)
                        ):
                            violations.append(
                                f"{rel}:{node.lineno}: "
                                f"`or <empty>` on clinical field {sorted(clinical)}"
                            )

                # Pattern 5: d.get(key, default) where key ∈ CLINICAL_FIELDS
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "get"
                    and len(node.args) == 2
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value in CLINICAL_FIELDS
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: "
                        f"dict.get({node.args[0].value!r}, default) on clinical field"
                    )

        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
