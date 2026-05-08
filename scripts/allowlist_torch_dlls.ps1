# allowlist_torch_dlls.ps1
#
# PURPOSE:
#   Enumerate every .dll file under the active Python environment's torch/lib
#   directory and print the exact Set-AppLockerPolicy / New-AppLockerPolicy
#   commands required to allow-list them under Windows Defender Application
#   Control (WDAC) or AppLocker.
#
# SAFETY GUARANTEE:
#   This script ONLY writes to stdout via Write-Host. It NEVER invokes
#   Set-AppLockerPolicy, New-CIPolicy, or Set-CIPolicySetting itself.
#   The operator must review and run the printed commands manually as
#   Administrator.
#
# USAGE:
#   powershell -File scripts/allowlist_torch_dlls.ps1
#
# The output can be piped to a .ps1 file for review before execution:
#   powershell -File scripts/allowlist_torch_dlls.ps1 > allow_torch.ps1

$ErrorActionPreference = "Stop"

# Discover the torch/lib path from the active Python environment
$python = (Get-Command python).Source
$torchLib = & $python -c "import torch, os, sys; sys.stdout.write(os.path.join(os.path.dirname(torch.__file__), 'lib'))"

if (-not (Test-Path $torchLib)) {
    throw "torch/lib not found at $torchLib"
}

Write-Host "# ================================================================="
Write-Host "# AppLocker allow-list commands for PyTorch DLLs"
Write-Host "# Generated from: $torchLib"
Write-Host "# Run each line below as Administrator after reviewing it."
Write-Host "# ================================================================="
Write-Host ""

Get-ChildItem -Path $torchLib -Filter *.dll | ForEach-Object {
    $p = $_.FullName
    Write-Host "New-AppLockerPolicy -RuleType Publisher -User Everyone -FilePath `"$p`" -Optimize | Set-AppLockerPolicy -Merge"
}
