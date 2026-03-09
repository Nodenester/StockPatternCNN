@echo off
echo ============================================================
echo STOCK PATTERN CNN+TRANSFORMER - PRODUCTION TRAINING
echo ============================================================
echo.

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Install requirements
echo Installing requirements...
pip install -r requirements.txt -q

echo.
echo ============================================================
echo SELECT TRAINING MODE:
echo ============================================================
echo [1] Auto-tune batch size (find optimal settings)
echo [2] Quick test (5 epochs, ~2 hours)
echo [3] Full training with multi-GPU (50 epochs)
echo [4] Resume from checkpoint
echo [5] Custom command
echo.

set /p choice="Enter choice (1-5): "

if "%choice%"=="1" (
    echo.
    echo Running batch size auto-tuning...
    python train_production.py --auto-tune
)

if "%choice%"=="2" (
    echo.
    echo Starting quick test training...
    python train_production.py --epochs 5 --batch-size 256
)

if "%choice%"=="3" (
    echo.
    echo Starting full multi-GPU training...
    python train_production.py --multi-gpu --epochs 50 --batch-size 256 --grad-accum 2
)

if "%choice%"=="4" (
    echo.
    set /p ckpt="Enter checkpoint path (e.g., checkpoints/latest.pt): "
    python train_production.py --resume %ckpt%
)

if "%choice%"=="5" (
    echo.
    echo Available options:
    echo   --batch-size N      Batch size (default: 256)
    echo   --epochs N          Number of epochs (default: 50)
    echo   --lr N              Learning rate (default: 3e-4)
    echo   --multi-gpu         Use all GPUs
    echo   --grad-accum N      Gradient accumulation steps
    echo   --resume PATH       Resume from checkpoint
    echo   --auto-tune         Find optimal batch size
    echo   --no-compile        Disable torch.compile
    echo   --no-ema            Disable EMA
    echo.
    set /p cmd="Enter command: python train_production.py "
    python train_production.py %cmd%
)

echo.
echo ============================================================
echo Training complete! Check tensorboard with:
echo   tensorboard --logdir runs
echo ============================================================
pause
