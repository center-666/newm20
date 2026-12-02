$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\run_mpc.py" --viewer --seconds 30 @args
if ($LASTEXITCODE -ne 0) { throw "MPC simulation failed (exit $LASTEXITCODE)" }
