param(
    [ValidateSet('flat','rough','stairs-up','stairs-down')][string]$Terrain='flat',
    [double]$Seconds=30,
    [double]$Vx=0.2,
    [double]$Height=0.08,
    [double]$Depth=0.30,
    [string]$Bundle='',
    [switch]$Headless,
    [switch]$Stand
)
$ErrorActionPreference='Stop'
$pythonPath=Join-Path (Split-Path $PSScriptRoot -Parent) 'teacher_single_policy\.verify-venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw "Python environment not found: $pythonPath" }
$scriptPath=Join-Path $PSScriptRoot 'scripts\tools\sim2sim_m20.py'
$runArgs=@($scriptPath,'--terrain',$Terrain,'--seconds',"$Seconds",'--vx',"$Vx",'--height',"$Height",'--depth',"$Depth")
if ($Bundle) {$runArgs+=@('--bundle',$Bundle)}
if (-not $Headless) {$runArgs+='--viewer'}
if ($Stand) {$runArgs+='--stand'}
& $pythonPath @runArgs
exit $LASTEXITCODE
