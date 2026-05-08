"""
ZenithQuery Launcher — Medical Diagnostic RAG System.

Usage:
    python run.py                  # Start frontend + backend
    python run.py --backend-only   # Start only API server
    python run.py --frontend-only  # Start only frontend
    python run.py --download       # Download models first, then start
    python run.py --test           # Run test suite
    python run.py --benchmark      # Run diagnostic benchmark
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
import threading
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import startup_probe
startup_probe.run()

from src.diagnostic_rag.core.settings import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("diagnostic_rag")

BACKEND_PORT = 8000
FRONTEND_PORT = 5173


def kill_port(port: int) -> None:
    """Kill any process using the specified port."""
    try:
        if sys.platform == "win32":
            result = subprocess.run(
                ["netstat", "-ano"],
                capture_output=True,
                text=True
            )
            for line in result.stdout.split("\n"):
                if f":{port}" in line and "LISTENING" in line:
                    parts = line.split()
                    if len(parts) >= 5:
                        pid = parts[-1]
                        try:
                            subprocess.run(["taskkill", "/F", "/PID", pid],
                                         capture_output=True, text=True)
                            logger.info("Killed process %s on port %d", pid, port)
                        except Exception:
                            pass
        else:
            subprocess.run(["lsof", "-ti", f":{port}"], capture_output=True, text=True)
    except Exception:
        pass


def clear_ports() -> None:
    """Clear all required ports."""
    logger.info("Clearing ports %d and %d...", BACKEND_PORT, FRONTEND_PORT)
    kill_port(BACKEND_PORT)
    kill_port(FRONTEND_PORT)
    time.sleep(1)


def start_backend(host: str = "0.0.0.0", port: int = 8000, reload: bool = True) -> None:
    """Start the FastAPI server with uvicorn."""
    import uvicorn

    logger.info("Starting ZenithQuery API server on %s:%d", host, port)
    logger.info("System architecture:")
    logger.info("  LLM:       %s (4-bit NF4 + TurboQuant)", settings.llm_model_profile)
    logger.info("  Encoder:   %s", settings.embedding_model)
    logger.info("  Retrieval: Dual-layer (knowledge + episodic)")
    logger.info("  Reasoning: Competing hypothesis engine")
    logger.info("  Sessions:  SQLite patient profiles")

    uvicorn.run(
        "src.diagnostic_rag.api.server:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


def open_browser() -> None:
    """Open the browser to the frontend URL."""
    import webbrowser
    url = f"http://localhost:{FRONTEND_PORT}"
    time.sleep(2)
    logger.info("Opening browser at %s", url)
    webbrowser.open(url)


def start_frontend() -> None:
    """Start the Next.js frontend development server."""
    logger.info("Starting frontend on port %d", FRONTEND_PORT)

    frontend_dir = ROOT / "frontend"
    if sys.platform == "win32":
        proc = subprocess.Popen(
            ["cmd", "/c", "npm run dev"],
            cwd=str(frontend_dir),
            env={**os.environ, "PORT": str(FRONTEND_PORT)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            shell=True
        )
    else:
        proc = subprocess.Popen(
            ["npm", "run", "dev"],
            cwd=str(frontend_dir),
            env={**os.environ, "PORT": str(FRONTEND_PORT)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

    for line in proc.stdout:
        print(f"[frontend] {line.strip()}")


def run_both() -> None:
    """Start both frontend and backend."""
    clear_ports()

    # Start frontend in a thread
    frontend_thread = threading.Thread(target=start_frontend, daemon=True)
    frontend_thread.start()

    # Wait for frontend to start, then open browser
    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()

    # Start backend (blocking)
    start_backend(port=BACKEND_PORT, reload=False)


def download_models() -> None:
    """Download required models."""
    from src.diagnostic_rag.scripts.download_models import main as dl_main
    dl_main()


def run_tests() -> None:
    """Run the test suite."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        cwd=str(ROOT),
    )
    sys.exit(result.returncode)


def run_docker() -> None:
    """Run the full stack via Docker Compose (production mode).

    Builds and starts both backend and frontend containers with GPU support.
    The backend loads Qwen3-4B with NF4 quantization inside the container.
    """
    logger.info("Starting ZenithQuery in Docker production mode...")
    logger.info("Building and starting containers with GPU support...")
    try:
        subprocess.run(
            ["docker", "compose", "up", "--build"],
            cwd=str(ROOT),
            check=True,
        )
    except KeyboardInterrupt:
        logger.info("Shutting down Docker containers...")
        subprocess.run(["docker", "compose", "down"], cwd=str(ROOT))
    except FileNotFoundError:
        raise RuntimeError(
            "Docker not found. Install Docker Desktop and ensure 'docker compose' is available."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="ZenithQuery Launcher")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download models before starting",
    )
    parser.add_argument("--test", action="store_true", help="Run test suite")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmarks")
    parser.add_argument("--backend-only", action="store_true", help="Start only backend")
    parser.add_argument("--frontend-only", action="store_true", help="Start only frontend")
    parser.add_argument("--docker", action="store_true", help="Run via Docker Compose (production mode)")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help="Disable hot reload",
    )
    args = parser.parse_args()

    if args.test:
        run_tests()
        return

    if args.docker:
        run_docker()
        return

    if args.download:
        download_models()

    if args.frontend_only:
        clear_ports()
        start_frontend()
    elif args.backend_only:
        clear_ports()
        start_backend(host=args.host, port=args.port, reload=not args.no_reload)
    else:
        # Start both frontend and backend
        run_both()


if __name__ == "__main__":
    main()
