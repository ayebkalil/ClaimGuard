# On this PC the ClaimGuard demo has its own Docker volume and Qdrant port.
param([switch]$Mcp)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$env:CLAIMGUARD_DEMO = '1'
$env:QDRANT_URL = 'http://127.0.0.1:6343'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'

docker desktop start
if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop and retry.' }
docker start claimguard-demo-qdrant
if ($LASTEXITCODE -ne 0) { throw 'The prepared ClaimGuard container is missing.' }

$collection = & $python -c "from src.config import COLLECTION_NAME; print(COLLECTION_NAME)"
$countUrl = "$env:QDRANT_URL/collections/$collection/points/count"
$count = 0
for ($i = 0; $i -lt 20; $i++) {
    try {
        $info = Invoke-RestMethod -Method Post -Uri $countUrl -ContentType 'application/json' -Body '{"exact":true}' -TimeoutSec 2
        $count = $info.result.count
        if ($count -gt 0) { break }
    } catch { }
    Start-Sleep -Seconds 1
}
if (!$count) { throw 'Qdrant demo collection unavailable.' }
Write-Host "Qdrant: $count points  $env:QDRANT_URL/dashboard#/collections/$collection"
if ($Mcp) {
    & $python demo_mcp_client.py
} else {
    Write-Host 'ClaimGuard demo: http://127.0.0.1:8501'
    if (!(Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue)) {
        & $python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true --browser.gatherUsageStats=false
    } else {
        Write-Host 'Port 8501 is in use. Check for 100 demo tickets and fine-tuned MiniLM in the sidebar.'
    }
}
