# 🚀 OFFSEG - Quick Start for Python 3.13

## What is OFFSEG?
Semantic segmentation framework for off-road driving that identifies and classifies terrain types (grass, dirt, puddles, etc.) in **images and videos**.

## ⚡ Quick Start (3 Steps)

### Step 1: Install Dependencies
```bash
install_py313.bat
```
Wait for installation to complete (~5-10 minutes).

### Step 2: Setup Test Environment
```bash
.\venv\Scripts\activate
python setup_test_env.py
```

### Step 3: Add Images & Run
1. Copy test images to `test_images/` folder
2. Run the pipeline:

**Option A: Segmentation Only (Recommended)**
```bash
cd Pipeline
python pipeline_segmentation_only.py
```

**Option B: Full Pipeline (needs TF 2.15)**
```bash
pip install tensorflow==2.15.0
cd Pipeline
python pipeline_modern.py
```

Results will be in `test_results/` folder!

> **Note:** See `TENSORFLOW_COMPATIBILITY.md` for classification model issues.

## 📋 What You Need

✓ Python 3.13 (you have this)  
✓ Pre-trained models (already in `Models/` folder)  
✓ Test images (add to `test_images/` folder)  

## 🔍 Verify Installation

```bash
.\venv\Scripts\activate
python quick_test.py
```

Should show all tests passing.

## 📁 Project Structure

```
OFFSEG/
├── Models/
│   ├── BiSeNet_RUGD/model_final.pth      ✓ (38 MB)
│   └── Classification/keras_model.h5      ✓ (2.3 MB)
├── Pipeline/
│   └── pipeline_modern.py                 ← Run this
├── test_images/                           ← Add your images here
├── test_results/                          ← Results appear here
├── install_py313.bat                      ← Install dependencies
├── quick_test.py                          ← Verify installation
└── setup_test_env.py                      ← Setup directories
```

## 🎯 What Was Updated for Python 3.13

- ✅ Auto GPU/CPU detection
- ✅ Modern TensorFlow 2.x compatibility
- ✅ Updated NumPy/Pandas syntax
- ✅ Better error handling
- ✅ Progress reporting
- ✅ Command-line arguments

## 📖 Detailed Guides

- **PYTHON_313_SETUP.md** - Complete setup guide
- **RUN_TEST.md** - Testing instructions
- **VIDEO_PROCESSING_GUIDE.md** - Process videos frame-by-frame
- **TENSORFLOW_COMPATIBILITY.md** - TF model issue details
- **TESTING_GUIDE.md** - Original testing guide

## 🐛 Troubleshooting

**Installation fails?**
```bash
.\venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
```
Then run `install_py313.bat` again.

**No images found?**
Add `.jpg`, `.png`, or `.bmp` images to `test_images/` folder.

**Slow processing?**
Normal on CPU. Each image takes 5-10 seconds.

## 💡 Usage Examples

**Basic:**
```bash
cd Pipeline
python pipeline_modern.py
```

**Custom paths:**
```bash
python pipeline_modern.py --img-path ../my_images --output-path ../results
```

**Different model:**
```bash
python pipeline_modern.py --model bisenetv1
```

## 📊 Expected Results

Input: Off-road driving image  
Output: Colored segmentation mask showing:
- Traversable terrain
- Surface types (grass, dirt, puddles)
- Obstacle detection

## 🎓 Citation

If you use this project:
```bibtex
@INPROCEEDINGS{9551643,
  author={Viswanath, Kasi and Singh, Kartikeya and Jiang, Peng and Sujit, P.B. and Saripalli, Srikanth},
  booktitle={2021 IEEE 17th International Conference on Automation Science and Engineering (CASE)}, 
  title={OFFSEG: A Semantic Segmentation Framework For Off-Road Driving}, 
  year={2021},
  pages={354-359},
  doi={10.1109/CASE49439.2021.9551643}
}
```

## ✅ Checklist

- [ ] Run `install_py313.bat`
- [ ] Run `python quick_test.py` (all tests pass?)
- [ ] Run `python setup_test_env.py`
- [ ] Add images to `test_images/`
- [ ] Run `cd Pipeline && python pipeline_modern.py`
- [ ] Check results in `test_results/`

## 🆘 Need Help?

1. Run `python quick_test.py` to diagnose issues
2. Check `PYTHON_313_SETUP.md` for detailed instructions
3. Verify model files exist in `Models/` directory

---

**Ready to start?** Run `install_py313.bat` now! 🚀
