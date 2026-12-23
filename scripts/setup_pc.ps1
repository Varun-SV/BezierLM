# One-time setup on the Windows training PC. Run from the repository folder. Uses the CPU and network only.
param([int]$Workers = 4)  # processes for the dataset build; keep low while the PC is in use
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
function Run { & $args[0] $args[1..($args.Length - 1)]; if ($LASTEXITCODE -ne 0) { throw "Failed: $args" } }

if (-not (Test-Path .venv)) {
  if (Get-Command uv -ErrorAction SilentlyContinue) { Run uv venv --seed --python 3.12 .venv }
  else { Run py -3.12 -m venv .venv }
}
$python = '.venv\Scripts\python.exe'
Run $python -m pip install --upgrade pip
# The default Windows build of torch has no GPU support, so take it from the CUDA index.
Run $python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
Run $python -m pip install -e '.[dev,train]'
Run $python -m pytest -q
if (-not (Test-Path work\v1\summary.json)) { Run $python -m bezierlm dataset build --workers $Workers }
& $python -m bezierlm doctor
Write-Host 'If every check says ok, continue with the smoke run in RUNBOOK.md.'
