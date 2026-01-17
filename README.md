# Offroad-Segmentation

Semantic segmentation framework for off-road driving based on OFFSEG. Identifies and classifies terrain types in images and videos.

**Original Paper:** [OFFSEG: A Semantic segmentation framework for Offroad-Driving](https://arxiv.org/abs/2103.12417)

## 🚀 Quick Start

### 1. Install Dependencies
```bash
install_py313.bat
```

### 2. Setup Environment
```bash
.\venv\Scripts\activate
python setup_test_env.py
```

### 3. Process Images
```bash
cd Pipeline
python pipeline_segmentation_only.py --img-path ../test_images --output-path ../test_results
```

### 4. Process Videos
```bash
python pipeline_video.py --input your_video.mp4
```

## ⚡ GPU Acceleration (8x Faster!)

**GTX 1650: 0.6 fps (CPU) → 4.9 fps (GPU)**

```bash
# Check GPU
nvidia-smi

# Setup GPU (run once)
setup_gpu.bat
# Choose option 1 (CUDA 11.8)

# Process video (automatic GPU detection)
cd Pipeline
python pipeline_video.py --input your_video.mp4
```

## 📁 Project Structure

```
Offroad-Segmentation/
├── Models/                    # Pre-trained models
│   ├── BiSeNet_RUGD/         # Segmentation model
│   └── Classification/        # Terrain classification
├── Pipeline/                  # Main scripts
│   ├── pipeline_segmentation_only.py
│   ├── pipeline_modern.py
│   ├── pipeline_video.py
│   └── pipeline_video_batch.py
├── test_images/              # Input images
├── test_results/             # Output results
├── install_py313.bat         # Setup script
├── setup_gpu.bat             # GPU setup
└── quick_test.py             # Verify installation
```

## 🎬 Video Processing

### Process Single Video
```bash
cd Pipeline
python pipeline_video.py --input video.mp4
```

### Process with Overlay
```bash
python pipeline_video.py --input video.mp4 --blend --blend-alpha 0.5
```

### Batch Process Videos
```bash
python pipeline_video_batch.py --input-dir ../videos --output-dir ../results
```

## 🎯 Features

- ✅ Semantic segmentation for off-road terrain
- ✅ Image and video processing
- ✅ GPU acceleration support
- ✅ Python 3.13 compatible
- ✅ Modern PyTorch & TensorFlow

## 📊 Performance

| Mode | Device | Speed | Example (5s video) |
|------|--------|-------|-------------------|
| Video | CPU | 0.6 fps | ~8 minutes |
| Video | GPU | 15-30 fps | ~10-20 seconds |
| Image | CPU | 5-10s per image | - |
| Image | GPU | 1-2s per image | - |

## 🔧 Requirements

- Python 3.8+
- NVIDIA GPU (optional, for acceleration)
- Pre-trained models (included in Models/)

## 📥 Installation

```bash
# Clone repository
git clone https://github.com/yourusername/Offroad-Segmentation.git
cd Offroad-Segmentation

# Install dependencies
install_py313.bat

# Verify installation
.\venv\Scripts\activate
python quick_test.py
```

## 💡 Usage Examples

### Process Single Image
```bash
cd Pipeline
python pipeline_segmentation_only.py --img-path ../test_images/image.jpg
```

### Process Video
```bash
python pipeline_video.py --input video.mp4
```

### Process Video with Overlay
```bash
python pipeline_video.py --input video.mp4 --blend --blend-alpha 0.5
```

### Batch Process Videos
```bash
python pipeline_video_batch.py --input-dir ../videos --output-dir ../results
```

## 🎓 Original Work

Based on OFFSEG by Viswanath et al. (2021)

**Paper:** [OFFSEG: A Semantic Segmentation Framework For Off-Road Driving](https://arxiv.org/abs/2103.12417)

**Sample Videos:** [Google Drive](https://drive.google.com/drive/folders/1r7wsQMBsgJOwPNnP0I8DHEjxDEocsMGj?usp=sharing)

**Pre-trained Models:** [Download](https://drive.google.com/drive/folders/1a-DDJ0C6Q4Vfl5100pGQIbMCekD4xpV2?usp=sharing)

## 📝 Citation

If you use this project, please cite the original OFFSEG paper:

```bibtex
@INPROCEEDINGS{9551643,
  author={Viswanath, Kasi and Singh, Kartikeya and Jiang, Peng and Sujit, P.B. and Saripalli, Srikanth},
  booktitle={2021 IEEE 17th International Conference on Automation Science and Engineering (CASE)}, 
  title={OFFSEG: A Semantic Segmentation Framework For Off-Road Driving}, 
  year={2021},
  pages={354-359},
  doi={10.1109/CASE49439.2021.9551643}}
```

## 📜 License

See [LICENSE.md](LICENSE.md)

## 🔗 Related Work

- **Original OFFSEG:** [GitHub](https://github.com/kasiv008/OFFSEG)
- **Degradation Detection:** [Branch](https://github.com/kasiv008/OFFSEG/tree/Degradation-br)
- **CAMEL (Cost-maps):** [Project Page](https://sites.google.com/iiserb.ac.in/moonlab-camel/home)

---

**Ready to segment off-road terrain?** 🚗🌲

Run `install_py313.bat` to get started!


