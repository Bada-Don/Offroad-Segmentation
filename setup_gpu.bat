@echo off
echo ========================================
echo OFFSEG GPU Setup
echo ========================================
echo.

call .\venv\Scripts\activate

echo Checking current PyTorch installation...
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"
echo.

echo ========================================
echo GPU Setup Options
echo ========================================
echo.
echo 1. Install PyTorch with CUDA 11.8 (Recommended for most GPUs)
echo 2. Install PyTorch with CUDA 12.1 (For newer GPUs)
echo 3. Check NVIDIA GPU info
echo 4. Exit
echo.

set /p choice="Enter your choice (1-4): "

if "%choice%"=="1" goto cuda118
if "%choice%"=="2" goto cuda121
if "%choice%"=="3" goto checkgpu
if "%choice%"=="4" goto end

:cuda118
echo.
echo Installing PyTorch with CUDA 11.8...
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
echo.
echo ✓ Installation complete!
echo.
echo Verifying GPU support...
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
goto end

:cuda121
echo.
echo Installing PyTorch with CUDA 12.1...
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
echo.
echo ✓ Installation complete!
echo.
echo Verifying GPU support...
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
goto end

:checkgpu
echo.
echo Checking NVIDIA GPU...
nvidia-smi
echo.
echo If you see GPU information above, you have NVIDIA GPU support.
echo Check the CUDA Version line to see which CUDA version to install.
goto end

:end
echo.
pause
