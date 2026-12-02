param([int]$LocalPort = 16006)
$ErrorActionPreference = 'Stop'
$keyPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\zhongxin'))
if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf)) { throw "SSH key not found: $keyPath" }
$existing = Get-NetTCPConnection -LocalPort $LocalPort -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    try {
        $runs = Invoke-RestMethod "http://127.0.0.1:$LocalPort/data/runs" -TimeoutSec 5
        if ($runs -contains 'OnePolicy_current') {
            Start-Process "http://127.0.0.1:$LocalPort/#custom_scalars"
            Write-Host 'The existing OnePolicy TensorBoard connection is ready.'
            exit 0
        }
    } catch { }
    throw "Port $LocalPort is occupied by another service. Use -LocalPort 16007."
}
Write-Host 'Opening OnePolicy_current and V11_reference.'
Write-Host "After entering the SSH key passphrase, open http://127.0.0.1:$LocalPort/#custom_scalars"
Write-Host 'Keep this window open. Ctrl+C closes only the viewing connection.'
& ssh -N -T -i $keyPath -p 2222 -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -L "127.0.0.1:${LocalPort}:127.0.0.1:6006" root@10.12.92.139
exit $LASTEXITCODE
