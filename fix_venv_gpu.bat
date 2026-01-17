@echo off
echo ========================================
echo Fixing venv GPU Support
echo ========================================
echo.

cd /d "%~dp0"
call .\venv\Scripts\activate.bat

echo Uninstalling CPU-only PyTorch...
python -m pip uninstall -y torch torchvision
echo.

echo Installing GPU-enabled PyTorch (CUDA 11.8)...
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
echo.

echo ========================================
echo Verifying GPU Support
echo ========================================
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
echo.

echo ========================================
if errorlevel 1 (
    echo ✗ Installation failed
) else (
    echo ✓ GPU support enabled!
)
echo ========================================
pause
