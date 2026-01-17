# TensorFlow Model Compatibility Issue

## The Problem

The classification model (`Models/Classification/keras_model.h5`) was saved with an older version of Keras/TensorFlow and contains parameters that are incompatible with TensorFlow 2.16+.

**Error:** `Unrecognized keyword arguments passed to DepthwiseConv2D: {'groups': 1}`

## ✅ Solutions (Choose One)

### Solution 1: Run Segmentation Only (Recommended for Testing)

Use the segmentation-only version that skips terrain classification:

```bash
cd Pipeline
python pipeline_segmentation_only.py
```

**What you get:**
- ✓ 4-class semantic segmentation (works perfectly)
- ✓ Colored segmentation masks
- ✓ Grayscale class labels
- ✗ No terrain classification (grass/dirt/puddle)

**This is perfect for:**
- Testing the project
- Evaluating segmentation quality
- Understanding the pipeline

### Solution 2: Downgrade TensorFlow

Use an older TensorFlow version compatible with the model:

```bash
.\venv\Scripts\activate
pip uninstall tensorflow
pip install tensorflow==2.15.0
```

Then use the full pipeline:
```bash
cd Pipeline
python pipeline_modern.py
```

**What you get:**
- ✓ Full pipeline with classification
- ✓ Terrain type identification
- ✗ Older TensorFlow version

### Solution 3: Use Both Scripts

Keep current TensorFlow and use segmentation-only:

```bash
# For full segmentation
python pipeline_segmentation_only.py

# If you need classification, temporarily downgrade TF
pip install tensorflow==2.15.0
python pipeline_modern.py
pip install tensorflow  # Upgrade back
```

## Comparison

| Feature | Segmentation Only | Full Pipeline (TF 2.15) |
|---------|------------------|------------------------|
| Semantic Segmentation | ✓ | ✓ |
| 4-class output | ✓ | ✓ |
| Terrain Classification | ✗ | ✓ |
| K-means Clustering | ✗ | ✓ |
| Surface Type Detection | ✗ | ✓ |
| Python 3.13 Compatible | ✓ | ✓ |
| Latest TensorFlow | ✓ | ✗ |

## What Each Script Does

### `pipeline_segmentation_only.py`
1. Loads BiSeNet segmentation model
2. Segments image into 4 classes
3. Saves colored mask + grayscale labels
4. **Fast and simple**

### `pipeline_modern.py` (requires TF 2.15)
1. Loads BiSeNet segmentation model
2. Segments image into 4 classes
3. Extracts traversable regions
4. Applies K-means clustering
5. Classifies terrain types (grass/dirt/puddle)
6. Combines all masks
7. **Full feature set**

## Recommended Workflow

**For initial testing:**
```bash
# Use segmentation only
cd Pipeline
python pipeline_segmentation_only.py --img-path ../test_images --output-path ../test_results
```

**If you need full classification:**
```bash
# Downgrade TensorFlow temporarily
pip install tensorflow==2.15.0

# Run full pipeline
python pipeline_modern.py --img-path ../test_images --output-path ../test_results_full

# Upgrade back if needed
pip install --upgrade tensorflow
```

## Output Examples

### Segmentation Only Output:
```
test_results/
├── image1.jpg          # Colored segmentation (4 classes)
├── mask_image1.jpg     # Grayscale labels (0-3)
├── image2.jpg
└── mask_image2.jpg
```

### Full Pipeline Output:
```
test_results/
├── seg_image1.jpg      # Initial segmentation
├── image1.jpg          # Final with terrain classification
├── seg_image2.jpg
└── image2.jpg
```

## Why This Happened

The classification model was trained with Keras/TensorFlow 1.x or early 2.x, which used different parameter names for `DepthwiseConv2D` layers. TensorFlow 2.16+ removed support for the old `groups` parameter.

## Long-term Solution

Retrain the classification model with current TensorFlow:

1. Get the training data
2. Train a new MobileNet-based classifier
3. Save with current TensorFlow version
4. Replace `Models/Classification/keras_model.h5`

## Quick Reference

```bash
# Test segmentation only (no TF issues)
cd Pipeline
python pipeline_segmentation_only.py

# Test full pipeline (requires TF 2.15)
pip install tensorflow==2.15.0
python pipeline_modern.py

# Check what's installed
python quick_test.py
```

## Bottom Line

**The segmentation works perfectly!** The classification model has a compatibility issue, but you can:
- Use segmentation-only version (recommended for testing)
- Downgrade TensorFlow temporarily for full features
- Both approaches give you working semantic segmentation

The core OFFSEG functionality (BiSeNet segmentation) is fully compatible with Python 3.13 and modern libraries. 🎉
