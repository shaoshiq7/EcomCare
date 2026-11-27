param([switch]$SeedDemo, [switch]$IndexKnowledge)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.env')) {
    Copy-Item -LiteralPath '.env.example' -Destination '.env'
    Write-Host 'Created .env. Fill model API keys, database password and SECRET_KEY, then rerun.'
    exit 1
}
function Invoke-Compose {
    & docker compose -f compose.ecomcare.yaml @args
    if ($LASTEXITCODE -ne 0) { throw 'Docker Compose command failed.' }
}
Invoke-Compose up -d --build
if ($SeedDemo) { Invoke-Compose run --rm init python scripts/seed_data.py }
if ($IndexKnowledge) { Invoke-Compose run --rm init python scripts/etl_qdrant.py --dir data/knowledge }
Write-Host 'EcomCare: http://localhost:8000/app | Admin: http://localhost:8000/admin'
