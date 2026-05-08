"""
Startup Environment Validator — probes torch C++ extensions before any
src.diagnostic_rag module is imported.

Placement: workspace root (next to run.py), deliberately outside
src/diagnostic_rag/ so that importing this module does not trigger
torch-dependent imports through embedding_engine or llm_engine.
"""
from __future__ import annotations

import logging
import os
import platform
import sys
from pathlib import Path
from typing import NoReturn

logger = logging.getLogger("startup_probe")

WDAC_ERROR_CODE = 4551

_WDAC_MESSAGE = """
=====================================================================
STARTUP ABORTED: Windows Defender Application Control blocked a
required PyTorch runtime file.

Blocked file: {path}
Cause:        WDAC or Smart App Control policy denied load (WinError 4551).

Three supported remediation paths (pick one):

  (a) Run the backend inside the provided Docker image:
        docker build -f docker/Dockerfile.backend -t diagnostic-rag-backend .
        docker run --gpus all -p 8000:8000 diagnostic-rag-backend

  (b) Run the backend under WSL2 on this host:
        see docs/wsl-setup.md

  (c) Allow-list the specific torch DLLs with the bundled helper:
        powershell -File scripts/allowlist_torch_dlls.ps1
        (the helper prints the required Set-AppLockerPolicy /
         New-CIPolicyRule commands; it does NOT modify policy itself)

Do not edit the application to bypass this check; degraded fallbacks
are disallowed by Strict Mode.
=====================================================================
"""

_GENERIC_MESSAGE = """
=====================================================================
STARTUP ABORTED: A required PyTorch runtime file could not be loaded.

Exception class: {cls}
Message:         {msg}
File path:       {path}

Check that your Python environment has a working torch installation
and that no system policy is blocking DLL/shared-library loads.
=====================================================================
"""


def run() -> None:
    """Probe torch C++ extensions. Exit non-zero on failure. Log one line on success."""
    try:
        _probe()
    except OSError as exc:
        _classify_and_exit(exc)
    except (ImportError, RuntimeError) as exc:
        _report_and_exit(type(exc).__name__, str(exc), _extract_path(exc))


def _probe() -> None:
    """Import torch, exercise shm.dll, and check CUDA availability."""
    import torch  # may raise ImportError or OSError on DLL load failure

    _ = torch.randn(4).share_memory_()  # exercises shm.dll on Windows
    cuda_available = torch.cuda.is_available()  # touches CUDA runtime DLLs
    shm_path = _resolve_shm_path() if _is_windows() else None
    logger.info(
        "startup_probe ok: torch=%s cuda_available=%s shm_dll=%s",
        torch.__version__,
        cuda_available,
        shm_path or "n/a",
    )


def _classify_and_exit(exc: OSError) -> NoReturn:
    """Classify an OSError as WDAC (exit 3) or generic (exit 2)."""
    winerror = getattr(exc, "winerror", None)
    blocked_path = _extract_path(exc)
    if winerror == WDAC_ERROR_CODE:
        sys.stderr.write(_WDAC_MESSAGE.format(path=blocked_path))
        sys.exit(3)
    _report_and_exit("OSError", f"winerror={winerror} {exc}", blocked_path)


def _report_and_exit(cls: str, msg: str, path: str) -> NoReturn:
    """Emit the generic error message and exit with status 2."""
    sys.stderr.write(_GENERIC_MESSAGE.format(cls=cls, msg=msg, path=path))
    sys.exit(2)


def _extract_path(exc: BaseException) -> str:
    """Extract the file path from an exception, if available."""
    # Try exc.filename first (set by OSError for file-related errors)
    if hasattr(exc, "filename") and exc.filename:
        return str(exc.filename)
    # Try exc.filename2 (secondary path on some OSError subclasses)
    if hasattr(exc, "filename2") and exc.filename2:
        return str(exc.filename2)
    # Walk exc.args[0] looking for a token ending in .dll or .pyd
    if exc.args:
        msg = str(exc.args[0])
        for token in reversed(msg.split()):
            lower = token.lower().rstrip("'\"")
            if lower.endswith(".dll") or lower.endswith(".pyd"):
                return token.strip("'\"")
    return "<unknown>"


def _is_windows() -> bool:
    """Return True if running on Windows."""
    return platform.system() == "Windows"


def _resolve_shm_path() -> str | None:
    """Resolve the path to torch's shm.dll on Windows."""
    try:
        import torch

        torch_lib = Path(torch.__file__).parent / "lib"
        shm_dll = torch_lib / "shm.dll"
        if shm_dll.exists():
            return str(shm_dll)
        # Fallback: look for any shm-related dll
        for dll in torch_lib.glob("*shm*"):
            return str(dll)
    except Exception:
        pass
    return None
