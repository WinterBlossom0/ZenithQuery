# WSL2 Setup Guide

Remediation path (b) for WDAC-blocked `torch` DLLs on Windows hosts.
Run the DiagnosticRAG backend inside WSL2 to bypass Windows Defender Application Control restrictions.

## Prerequisites

- Windows 10 (build 19041+) or Windows 11
- Administrator access for WSL installation
- NVIDIA GPU with up-to-date Windows driver (the driver exposes CUDA inside WSL automatically)

## 1. Install WSL2 with Ubuntu 22.04

Open PowerShell as Administrator:

```powershell
wsl --install -d Ubuntu-22.04
```

Reboot if prompted, then launch the Ubuntu terminal and complete the initial user setup.

## 2. Install NVIDIA CUDA Toolkit (inside WSL)

```bash
# Remove any existing CUDA packages that may conflict
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg

# Add NVIDIA package repository
curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
  -o /tmp/cuda-keyring.deb
sudo dpkg -i /tmp/cuda-keyring.deb
sudo apt-get update

# Install CUDA toolkit (driver is provided by the Windows host)
sudo apt-get install -y cuda-toolkit-12-4
```

Verify CUDA is visible:

```bash
nvidia-smi
```

## 3. Install Python and project dependencies

```bash
sudo apt-get install -y python3.13 python3.13-venv python3-pip git

# Clone or mount the project (if not already available via /mnt/c/...)
cd /path/to/diagnostic-rag

# Create a virtual environment
python3.13 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## 4. Run the backend

```bash
source .venv/bin/activate
python run.py --backend-only
```

The API server starts on `http://localhost:8000`. WSL2 automatically forwards ports to the Windows host, so you can reach it from your Windows browser at the same address.

## Notes

- The Windows NVIDIA driver handles GPU access inside WSL2; do **not** install a separate Linux NVIDIA driver.
- If `nvidia-smi` is not found, ensure your Windows NVIDIA driver is version 525+ and WSL is up to date (`wsl --update`).
- For the frontend, either run it natively on Windows (`cd frontend && npm run dev`) or install Node.js inside WSL and run the full stack with `python run.py`.
