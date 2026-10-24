# AuthentiScan - Start All Microservices & Frontend
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "       Starting AuthentiScan Services    " -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# 1. Start ML Inference Service (Port 8001)
Write-Host "Starting ML Inference Service on http://127.0.0.1:8001..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ScriptDir\ml-inference-service'; Write-Host '--- ML Inference Service (Port 8001) ---' -ForegroundColor Green; python -m uvicorn main:app --host 127.0.0.1 --port 8001"

Start-Sleep -Seconds 2

# 2. Start History Service (Port 8002)
Write-Host "Starting History Service on http://127.0.0.1:8002..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ScriptDir\history-service'; Write-Host '--- History Service (Port 8002) ---' -ForegroundColor Green; python -m uvicorn main:app --host 127.0.0.1 --port 8002"

Start-Sleep -Seconds 2

# 3. Start API Gateway (Port 8000)
Write-Host "Starting API Gateway on http://127.0.0.1:8000..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ScriptDir\api-gateway'; Write-Host '--- API Gateway (Port 8000) ---' -ForegroundColor Green; python -m uvicorn main:app --host 127.0.0.1 --port 8000"

Start-Sleep -Seconds 2

# 4. Start Frontend (Port 5173)
Write-Host "Starting Frontend on http://localhost:5173..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ScriptDir\frontend'; Write-Host '--- Frontend Dev Server (Port 5173) ---' -ForegroundColor Green; npm run dev -- --host 127.0.0.1 --port 5173"

Start-Sleep -Seconds 3

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host " All services started!" -ForegroundColor Cyan
Write-Host " Frontend:    http://localhost:5173" -ForegroundColor Yellow
Write-Host " API Gateway: http://127.0.0.1:8000" -ForegroundColor Yellow
Write-Host " ML Service:  http://127.0.0.1:8001" -ForegroundColor Yellow
Write-Host " History API: http://127.0.0.1:8002" -ForegroundColor Yellow
Write-Host "=========================================" -ForegroundColor Cyan

Start-Process "http://localhost:5173"
