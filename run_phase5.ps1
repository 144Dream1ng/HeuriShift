param([string]$EnvRoot = '..\EvoSR\.venv', [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHON_JULIACALL_EXE = (Resolve-Path "$EnvRoot\julia_env\pyjuliapkg\install\bin\julia.exe").Path
$env:PYTHON_JULIACALL_PROJECT = (Resolve-Path 'scratch\julia').Path
$env:JULIA_PKG_OFFLINE = 'true'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
if ($CheckOnly) {
    & .\.venv\Scripts\python.exe -c 'import sr_evaluate'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & "$EnvRoot\Scripts\python.exe" -c 'import sr_experiment as s; print(s.pysr.__version__, s.pysr.jl.seval("VERSION"))'
    exit $LASTEXITCODE
}
$lock = [IO.File]::Open((Join-Path $PSScriptRoot 'scratch/phase5.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    & "$EnvRoot\Scripts\python.exe" -u sr_experiment.py results/phase5
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & .\.venv\Scripts\python.exe -u sr_evaluate.py results/phase5
    exit $LASTEXITCODE
} finally {
    $lock.Dispose()
}
