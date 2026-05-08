"""AST test that ``api/server.py`` has no legacy getters, globals, or lru_cache.

Validates: Requirements 6.4, 8.5, 16.1, 16.2, 16.3, 16.4, 16.5

After the refactor, ``server.py`` is a thin adapter: it must not define any
module-level ``_get_*`` function, any module-level mutable assignment to
``TRACE_STORE`` / ``CHAT_HISTORY`` / agent singletons, or import ``lru_cache``
from ``functools``.
"""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent.parent.parent / "src" / "diagnostic_rag"


class LegacyRemovalTest(unittest.TestCase):
    """Req 16: server.py has no legacy getters, no TRACE_STORE/CHAT_HISTORY, no lru_cache."""

    def test_no_legacy_getters_or_globals(self) -> None:
        """Parse server.py; assert no forbidden top-level nodes remain."""
        path = SRC_ROOT / "api" / "server.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        violations: list[str] = []

        forbidden_names = {
            "TRACE_STORE",
            "CHAT_HISTORY",
            "_main_agent",
            "_memory_agent",
            "_ROUTER_AGENT",
            "_SYMPTOM_EXPLAINER",
        }
        get_re = re.compile(r"^_get_")

        for node in tree.body:
            # FunctionDef whose name starts with _get_
            if isinstance(node, ast.FunctionDef) and get_re.match(node.name):
                violations.append(
                    f"server.py:{node.lineno}: legacy getter {node.name}"
                )

            # Assign / AnnAssign with a forbidden target name
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                if isinstance(node, ast.Assign):
                    targets = node.targets
                else:
                    targets = [node.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Name) and tgt.id in forbidden_names:
                        violations.append(
                            f"server.py:{node.lineno}: forbidden global {tgt.id}"
                        )

            # ImportFrom functools with lru_cache in the name list
            if isinstance(node, ast.ImportFrom) and node.module == "functools":
                for alias in node.names:
                    if alias.name == "lru_cache":
                        violations.append(
                            f"server.py:{node.lineno}: "
                            f"forbidden import lru_cache from functools"
                        )

        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
