# GPU Setup Guide for OFFSEG

## Current Performance
- **CPU**: 0.6 fps (1.625s per frame) ❌ Very slow
- **GPU**: 15-30 fps expected ✅ 25-50x faster!

## Quick GPU Setup

### Step 1: Check if you have NVIDIA GPU

```bash
nvidia-smi
```

If this shows your GPU info, you're ready for GPU acceleration!

### Step 2: Install PyTorch with CUDA

**Option A: Automated (Recommended)**
```bash
setup_gpu.bat
```
Choose option 1 (CUDA 11.8) or 2 (CUDA 12.1) based on your GPU.

**Option B: Manual Installation**

For CUDA 11.8 (most compatible):
```bash
.\venv\Scripts\activate
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

For CUDA 12.1 (newer GPUs):
```bash
.\venv\Scripts\activate
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Step 3: Verify GPU Support

```bash
.\venv\Scripts\activate
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

Should show:
```
CUDA available: True
GPU: NVIDIA GeForce RTX 3060 (or your GPU model)
```

### Step 4: Run Video Processing with GPU

```bash
cd Pipeline
python pipeline_video.py --input "C:\Users\harsh\Downloads\Hackx\input.mp4"
```

The script automatically detects and uses GPU if available!

## Expected Performance Improvement

| Device | FPS | Time for 317 frames (5.37s video) |
|--------|-----|-----------------------------------|
| CPU | 0.6 fps | 515 seconds (~8.5 minutes) |
| GPU | 15-30 fps | 10-20 seconds |

**Speed improvement: 25-50x faster!** 🚀

## Troubleshooting

### "CUDA not available" after installation

1. Check NVIDIA drivers are installed:
```bash
nvidia-smi
```

2. Reinstall PyTorch with correct CUDA version:
```bash
# Check your CUDA version from nvidia-smi output
# Then install matching PyTorch version
```

### "Out of memory" error

Reduce batch size or video resolution:
```bash
# Resize video first
ffmpeg -i input.mp4 -vf scale=1280:720 input_720p.mp4
python pipeline_video.py --input input_720p.mp4
```

### Still using CPU

The pipeline automatically detects GPU. Check with:
```python
import torch
print(torch.cuda.is_available())  # Should be True
```

## Which CUDA Version?

Run `nvidia-smi` and check the "CUDA Version" line:
- CUDA 11.x → Install PyTorch with CUDA 11.8
- CUDA 12.x → Install PyTorch with CUDA 12.1

When in doubt, use CUDA 11.8 (most compatible).

## Quick Commands

```bash
# Check GPU
nvidia-smi

# Setup GPU support
setup_gpu.bat

# Verify
python -c "import torch; print(torch.cuda.is_available())"

# Process video (will auto-use GPU)
cd Pipeline
python pipeline_video.py --input your_video.mp4
```

Your 5-second video will process in ~10-20 seconds instead of 8+ minutes! 🎉
