param([string]$Bundle='')
$ErrorActionPreference='Stop'
$pythonPath=Join-Path (Split-Path $PSScriptRoot -Parent) 'teacher_single_policy\.verify-venv\Scripts\python.exe'
$scriptPath=Join-Path $PSScriptRoot 'scripts\tools\m20_workbench.py'
$arguments=@($scriptPath)
if ($Bundle) {$arguments+=@('--bundle',$Bundle)}
& $pythonPath @arguments
exit $LASTEXITCODE
