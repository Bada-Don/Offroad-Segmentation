# Offroad Segmentation - Inference Guide

Semantic segmentation for offroad terrain using DINOv2 backbone with custom segmentation head.

## 📁 Project Structure

```
Offroad_Segmentation/
├── run_inference.py                    # Main inference script
├── run.bat                             # Quick run script (Windows)
├── segmentation_head_best.pth          # Trained model weights
├── Offroad_Segmentation_Training_Dataset/
│   └── Offroad_Segmentation_Training_Dataset/
│       ├── train/                      # Training data
│       └── val/                        # Validation data (use this!)
│           ├── Color_Images/           # Input images
│           └── Segmentation/           # Ground truth masks
└── Results/                            # Output folder (created after running)
    ├── metrics.txt                     # IoU scores
    └── visuals/                        # Segmentation visualizations
```

## 🚀 Quick Start

### Option 1: One-Click (Windows)
Double-click **`run.bat`**

### Option 2: Command Line
```bash
python run_inference.py --data_path "Offroad_Segmentation_Training_Dataset/Offroad_Segmentation_Training_Dataset/val" --model_path "segmentation_head_best.pth" --output_dir "Results"
```

## 📋 Requirements

Install dependencies:
```bash
pip install torch torchvision opencv-python pillow numpy tqdm
```

**Python:** 3.8+  
**GPU:** CUDA-enabled GPU recommended (will auto-fallback to CPU)

## ⚙️ Configuration

The script uses these settings (defined in `run_inference.py`):

- **Image Size:** 896 x 518
- **Backbone:** DINOv2 ViT-Base (vitb14_reg)
- **Classes:** 10 terrain types
- **Kernel Size:** 7x7 (for better quality)

## 🎨 Segmentation Classes

| Class | Color | Description |
|-------|-------|-------------|
| Background | Black | General background |
| Trees | Green | Tree structures |
| Lush Bushes | Lime | Green vegetation |
| Dry Grass | Tan | Dried grass areas |
| Dry Bushes | Brown | Dried bushes |
| Ground Clutter | Olive | Small debris |
| Logs | Dark Brown | Fallen logs |
| Rocks | Gray | Rocky terrain |
| Landscape | Sienna | General terrain |
| Sky | Sky Blue | Sky regions |

## 📊 Output

After running, you'll find:

### 1. Metrics (`Results/metrics.txt`)
```
Mean IoU: 0.XXXX

Per-Class IoU:
Background    : 0.XXXX
Trees         : 0.XXXX
Lush Bushes   : 0.XXXX
...
```

### 2. Visualizations (`Results/visuals/`)
Side-by-side comparison images:
- **Left:** Original image
- **Middle:** Overlay (prediction + original)
- **Right:** Segmentation mask

By default, saves every 50th image. Use `--save_all` to save all images.

## 🔧 Advanced Usage

### Save All Visualizations
```bash
python run_inference.py --data_path "path/to/data" --model_path "segmentation_head_best.pth" --output_dir "Results" --save_all
```

### Run on Test Images (No Metrics)
```bash
python run_inference.py --data_path "Offroad_Segmentation_testImages/Offroad_Segmentation_testImages" --model_path "segmentation_head_best.pth" --output_dir "Test_Results"
```

### Custom Output Directory
```bash
python run_inference.py --data_path "path/to/data" --model_path "segmentation_head_best.pth" --output_dir "My_Results"
```

## 📈 Performance

- **Speed:** ~2.2 images/second (GPU)
- **Validation Set:** 317 images
- **Total Time:** ~2-3 minutes

## 🎯 For Reports/Presentations

1. **IoU Scores:** Copy from `Results/metrics.txt`
2. **Best Visuals:** Browse `Results/visuals/` and select 3-5 examples
3. **Look for:**
   - Clear class boundaries
   - Accurate terrain classification
   - Good handling of shadows/lighting
   - Proper sky segmentation

## 🔍 Model Details

**Architecture:**
- **Backbone:** DINOv2 ViT-Base (768-dim features)
- **Head:** ConvNeXt-style segmentation head
  - Stem: 7x7 conv (768 → 128 channels)
  - Block: Depthwise 7x7 + Pointwise 1x1
  - Classifier: 1x1 conv (128 → 10 classes)
- **Parameters:** ~19M (head only, backbone frozen)

**Training:**
- Dataset: Offroad terrain images
- Resolution: 896 x 518
- Augmentation: Standard transforms
- Loss: Cross-entropy

## ⚠️ Troubleshooting

### "CUDA out of memory"
- Script will automatically use CPU
- Close other GPU applications
- Reduce batch size (modify script if needed)

### "Model architecture mismatch"
- Ensure you're using `segmentation_head_best.pth`
- Don't use other .pth files

### Slow processing
- Normal on CPU (~10x slower than GPU)
- Expected: 2-3 minutes on GPU, 20-30 minutes on CPU

### No ground truth masks
- If running on test images without masks, you won't get IoU metrics
- Only predictions will be saved

## 📝 Notes

- The model uses **7x7 kernels** for better quality (not 3x3)
- Predictions are upsampled to original image resolution
- Ground truth masks use specific pixel values (0, 100, 200, etc.)
- The script automatically maps these to class indices (0-9)

## 🎓 Citation

If using this code, please cite:
- DINOv2: [https://github.com/facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
- Your dataset/paper information here

## 📧 Support

For issues or questions:
1. Check that all paths are correct
2. Verify all dependencies are installed
3. Ensure you have the correct model file (19MB)

---

**Ready to run?** Just execute `run.bat` or use the command line!
