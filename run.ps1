# PowerShell script for training
param(
    [switch]$AutoTune,
    [switch]$Quick,
    [switch]$Full,
    [string]$Resume,
    [int]$BatchSize = 256,
    [int]$Epochs = 50,
    [switch]$MultiGPU
)

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "STOCK PATTERN CNN+TRANSFORMER - PRODUCTION TRAINING" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# Create/activate venv
if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
}

# Activate
& .\venv\Scripts\Activate.ps1

# Install requirements
Write-Host "Installing requirements..." -ForegroundColor Yellow
pip install -r requirements.txt -q

Write-Host ""

# Build command
$cmd = "python train_production.py"

if ($AutoTune) {
    Write-Host "Running batch size auto-tuning..." -ForegroundColor Green
    $cmd += " --auto-tune"
}
elseif ($Quick) {
    Write-Host "Starting quick test (5 epochs)..." -ForegroundColor Green
    $cmd += " --epochs 5 --batch-size $BatchSize"
}
elseif ($Full) {
    Write-Host "Starting full training..." -ForegroundColor Green
    $cmd += " --epochs $Epochs --batch-size $BatchSize"
    if ($MultiGPU) {
        $cmd += " --multi-gpu --grad-accum 2"
    }
}
elseif ($Resume) {
    Write-Host "Resuming from $Resume..." -ForegroundColor Green
    $cmd += " --resume $Resume"
}
else {
    Write-Host "Usage:" -ForegroundColor Yellow
    Write-Host "  .\run.ps1 -AutoTune              # Find optimal batch size"
    Write-Host "  .\run.ps1 -Quick                 # Quick 5 epoch test"
    Write-Host "  .\run.ps1 -Full -MultiGPU        # Full training with both GPUs"
    Write-Host "  .\run.ps1 -Resume 'path.pt'      # Resume from checkpoint"
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  -BatchSize N   Set batch size (default: 256)"
    Write-Host "  -Epochs N      Set epochs (default: 50)"
    Write-Host "  -MultiGPU      Use both GPUs"
    exit
}

Write-Host ""
Write-Host "Running: $cmd" -ForegroundColor Cyan
Write-Host ""

Invoke-Expression $cmd

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Training complete! View logs with:" -ForegroundColor Green
Write-Host "  tensorboard --logdir runs" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan
