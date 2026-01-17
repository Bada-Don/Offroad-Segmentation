@echo off
echo ========================================
echo OFFSEG Installation for Python 3.13
echo ========================================
echo.

call .\venv\Scripts\activate

echo Step 1: Installing build tools...
python -m pip install --upgrade pip setuptools wheel
echo.

echo Step 2: Installing core dependencies...
pip install numpy opencv-python pandas Pillow scikit-learn tqdm
echo.

echo Step 3: Installing PyTorch (CPU version)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
echo.

echo Step 4: Installing TensorFlow...
pip install tensorflow
echo.

echo Step 5: Installing fast-pytorch-kmeans...
pip install fast-pytorch-kmeans
echo.

echo ========================================
echo Installation Complete!
echo ========================================
echo.
echo Running verification test...
python quick_test.py
echo.

pause
