$ErrorActionPreference = "Stop"

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    throw "Ambiente virtual não encontrado em .venv."
}

$python = Resolve-Path ".\.venv\Scripts\python.exe"

Write-Host "Compilando os módulos alterados..." -ForegroundColor Cyan
& $python -m compileall -q api core desktop tools voice

Write-Host "Executando os testes..." -ForegroundColor Cyan
& $python -m pytest -q

Write-Host "Validação concluída." -ForegroundColor Green
