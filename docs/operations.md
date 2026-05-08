# Operations

## Runtime Baseline

- Python 3.13
- Local non-gated GGUF model file in `models/`
- `LLM_MODEL_HF_ID` and `LLM_MODEL_GGUF_FILENAME` pinned to one repo/file

## Start Backend

```bash
python run.py --host 0.0.0.0 --port 8000
```

## Start Frontend

```bash
cd frontend
npm run dev
```

## Download Models

```bash
python -m src.diagnostic_rag.scripts.download_models
```

## Docker

```bash
docker compose up --build
```

## Performance Budget — Reference Environment

The explainability suite latency budgets (Requirement 13) are measured against the following reference environment:

| Component | Specification |
|-----------|--------------|
| GPU | NVIDIA RTX 4090 or equivalent with ≥ 16 GB VRAM |
| System RAM | 32 GB |
| Python | 3.13 |
| PyTorch | ≥ 2.3 |
| Encoder | BioClinical/PubMedBERT loaded on CUDA |
| Warmup | Two-query warmup to amortize encoder JIT before measurement |

**Latency budgets (wall-clock, all five new attributors at default parameters):**

| `top_k` | Budget |
|---------|--------|
| 16 | 6 000 ms |
| 32 | 12 000 ms |

If total explainability latency exceeds 2× the applicable budget, the API emits a `WARNING`-level log with per-attributor latencies.

## Frontend Port and CORS Configuration

`run.py` sets `FRONTEND_PORT = 5173` and launches the Next.js dev server on that port. The backend's `CORS_ORIGINS` default includes:

| Origin | Purpose |
|--------|---------|
| `http://localhost:5173` | Matches `FRONTEND_PORT` in `run.py` (Vite/Next dev server) |
| `http://127.0.0.1:5173` | Loopback alias for the same dev server |
| `http://localhost:3000` | Default Next.js port (for standalone `npm run dev` without `run.py`) |

To override, set the `CORS_ORIGINS` environment variable to a comma-separated list of allowed origins before starting the backend.

## Windows WDAC Remediation

The startup probe (`startup_probe.py`) validates that PyTorch C++ extension DLLs
can be loaded before any `src.diagnostic_rag` module is imported. On Windows hosts
where **Windows Defender Application Control (WDAC)** or Smart App Control is
active, the probe may encounter `[WinError 4551]` — indicating that WDAC policy
has blocked a required DLL (typically `torch\lib\shm.dll` or a CUDA runtime
library).

When this error is detected the process exits with **code 3** and prints an
actionable remediation message. The three supported remediation paths are:

### (a) Docker

Run the backend inside the provided Docker image, which bypasses host-level WDAC
policy entirely:

```bash
docker build -f docker/Dockerfile.backend -t diagnostic-rag-backend .
docker run --gpus all -p 8000:8000 diagnostic-rag-backend
```

### (b) WSL2

Run the backend under WSL2 on the same Windows host. WSL2 uses its own Linux
kernel and is not subject to WDAC DLL-load restrictions.

See [`docs/wsl-setup.md`](wsl-setup.md) for the full setup guide.

### (c) Allow-list torch DLLs

Use the bundled PowerShell helper to generate the exact allow-list commands for
your environment:

```powershell
powershell -File scripts/allowlist_torch_dlls.ps1
```

The script enumerates every `.dll` under the active Python environment's
`torch/lib` directory and prints the required `New-AppLockerPolicy` /
`Set-AppLockerPolicy` commands. **It does NOT modify system policy itself** — the
operator must review and run the printed commands manually as Administrator.

See [`scripts/allowlist_torch_dlls.ps1`](../scripts/allowlist_torch_dlls.ps1) for
the full script source.
