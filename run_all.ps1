# Run from any directory after installing the README prerequisites.
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Python = Join-Path $Root 'ml-service\.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { throw "Create ml-service/.venv and install requirements.txt first (see README)." }
if (-not (Test-Path (Join-Path $Root 'frontend\node_modules'))) { throw "Run npm ci in frontend first." }
$Api = Start-Process -PassThru -FilePath $Python -WorkingDirectory (Join-Path $Root 'ml-service') -ArgumentList '-m uvicorn main:app --host 127.0.0.1 --port 8000'
try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        if ($Api.HasExited) { throw "AuthentiScan API exited before startup completed." }
        try {
            $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2
            if ($health.status -eq 'ok') { $ready = $true; break }
        } catch { Start-Sleep -Seconds 1 }
    }
    if (-not $ready) { throw "AuthentiScan API did not become healthy." }
    Push-Location (Join-Path $Root 'frontend')
    try { npm run dev -- --host 127.0.0.1 --port 5173 --strictPort } finally { Pop-Location }
} finally {
    if (-not $Api.HasExited) { Stop-Process -Id $Api.Id }
}
