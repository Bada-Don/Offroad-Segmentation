# OFFSEG Video Processing Guide

Yes! OFFSEG can process videos frame-by-frame to create segmented videos.

## 🎥 Video Processing Scripts

### 1. Single Video Processing
**Script:** `Pipeline/pipeline_video.py`

Process one video at a time with full control.

### 2. Batch Video Processing
**Script:** `Pipeline/pipeline_video_batch.py`

Process multiple videos in a directory automatically.

## 🚀 Quick Start

### Process a Single Video

```bash
cd Pipeline
python pipeline_video.py --input ../test_videos/video.mp4
```

Output: `test_videos/video_segmented.mp4`

### Process Multiple Videos

```bash
python pipeline_video_batch.py --input-dir ../test_videos --output-dir ../test_results
```

## 📖 Usage Examples

### Basic Video Processing

```bash
# Process single video
python pipeline_video.py -i video.mp4

# Custom output name
python pipeline_video.py -i video.mp4 -o segmented_output.mp4

# Use BiSeNetV1
python pipeline_video.py -i video.mp4 --model bisenetv1
```

### Blended Output (Overlay)

Blend segmentation with original video for better visualization:

```bash
# 50/50 blend (default)
python pipeline_video.py -i video.mp4 --blend

# More original (70% original, 30% segmentation)
python pipeline_video.py -i video.mp4 --blend --blend-alpha 0.7

# More segmentation (30% original, 70% segmentation)
python pipeline_video.py -i video.mp4 --blend --blend-alpha 0.3
```

### Batch Processing

```bash
# Process all MP4 files
python pipeline_video_batch.py -i ../test_videos -o ../results

# Process AVI files
python pipeline_video_batch.py -i ../videos -o ../output --pattern "*.avi"

# Batch with blending
python pipeline_video_batch.py -i ../videos -o ../output --blend --blend-alpha 0.6
```

## 🎬 Complete Examples

### Example 1: Off-road Driving Video

```bash
cd Pipeline

# Download or copy your off-road video
# Process it
python pipeline_video.py \
  --input ../test_videos/offroad_drive.mp4 \
  --output ../results/offroad_segmented.mp4 \
  --model bisenetv2

# With overlay for comparison
python pipeline_video.py \
  --input ../test_videos/offroad_drive.mp4 \
  --output ../results/offroad_overlay.mp4 \
  --blend --blend-alpha 0.5
```

### Example 2: Multiple Videos

```bash
# Setup
mkdir ../test_videos
mkdir ../video_results

# Copy your videos to test_videos/

# Process all
python pipeline_video_batch.py \
  --input-dir ../test_videos \
  --output-dir ../video_results \
  --model bisenetv2
```

## 📊 Output Information

During processing, you'll see:

```
Using device: cpu
Loading segmentation model...
✓ Model loaded from ../Models/BiSeNet_RUGD/model_final.pth

Video properties:
  Resolution: 1920x1080
  FPS: 30
  Total frames: 900
  Duration: 30.00s

Processing video...
------------------------------------------------------------
  Frame 900/900 (100.0%) | 8.5 fps | ETA: 0.0s
------------------------------------------------------------
✓ Processed 900 frames in 105.88s
  Average: 0.118s per frame (8.5 fps)
  Output saved to: video_segmented.mp4

✓ Video processing complete!
  Mode: Segmentation only
```

## ⚡ Performance

### CPU Processing
- **Resolution:** 1920x1080
- **Speed:** ~5-10 fps
- **30-second video:** ~3-6 minutes

### GPU Processing (if available)
- **Resolution:** 1920x1080
- **Speed:** ~20-30 fps
- **30-second video:** ~1-2 minutes

### Tips for Faster Processing
1. Use GPU if available (CUDA)
2. Reduce video resolution before processing
3. Process shorter clips
4. Use BiSeNetV1 (slightly faster than V2)

## 🎨 Output Modes

### 1. Segmentation Only (Default)
Pure segmentation mask with colored classes.

```bash
python pipeline_video.py -i video.mp4
```

**Use for:**
- Analysis and research
- Training data generation
- Clear class visualization

### 2. Blended/Overlay Mode
Original video blended with segmentation.

```bash
python pipeline_video.py -i video.mp4 --blend --blend-alpha 0.5
```

**Use for:**
- Presentations and demos
- Visual comparison
- Better context understanding

**Alpha values:**
- `0.0` = Segmentation only
- `0.5` = 50/50 blend (recommended)
- `1.0` = Original only

## 📁 File Organization

```
project/
├── test_videos/              # Input videos
│   ├── video1.mp4
│   ├── video2.mp4
│   └── video3.mp4
├── video_results/            # Output videos
│   ├── video1_segmented.mp4
│   ├── video2_segmented.mp4
│   └── video3_segmented.mp4
└── Pipeline/
    ├── pipeline_video.py
    └── pipeline_video_batch.py
```

## 🔧 Command Reference

### Single Video (`pipeline_video.py`)

| Argument | Description | Default |
|----------|-------------|---------|
| `--input, -i` | Input video path | Required |
| `--output, -o` | Output video path | `input_segmented.mp4` |
| `--model` | Model type (bisenetv1/v2) | `bisenetv2` |
| `--weight-path` | Model weights path | `../Models/BiSeNet_RUGD/model_final.pth` |
| `--blend` | Enable blending | `False` |
| `--blend-alpha` | Blend ratio (0-1) | `0.5` |

### Batch Processing (`pipeline_video_batch.py`)

| Argument | Description | Default |
|----------|-------------|---------|
| `--input-dir, -i` | Input directory | Required |
| `--output-dir, -o` | Output directory | Required |
| `--pattern` | File pattern | `*.mp4` |
| `--model` | Model type | `bisenetv2` |
| `--weight-path` | Model weights | `../Models/BiSeNet_RUGD/model_final.pth` |
| `--blend` | Enable blending | `False` |
| `--blend-alpha` | Blend ratio | `0.5` |

## 🎯 Supported Formats

**Input formats:**
- MP4 (`.mp4`)
- AVI (`.avi`)
- MOV (`.mov`)
- MKV (`.mkv`)
- Any format supported by OpenCV

**Output format:**
- MP4 (`.mp4`) with H.264 codec

## 💡 Tips & Tricks

### 1. Test on Short Clip First
```bash
# Extract 10-second clip for testing
ffmpeg -i long_video.mp4 -t 10 test_clip.mp4

# Process test clip
python pipeline_video.py -i test_clip.mp4
```

### 2. Reduce Resolution for Speed
```bash
# Resize video before processing
ffmpeg -i input.mp4 -vf scale=1280:720 input_720p.mp4

# Process smaller video (faster)
python pipeline_video.py -i input_720p.mp4
```

### 3. Process Overnight
```bash
# Process large batch overnight
nohup python pipeline_video_batch.py -i videos -o results &
```

### 4. Monitor Progress
The script shows real-time progress:
- Current frame / Total frames
- Percentage complete
- Processing FPS
- Estimated time remaining

## 🐛 Troubleshooting

### "Could not open video"
- Check video file exists
- Verify video format is supported
- Try converting with ffmpeg

### "Could not create output video"
- Check output directory exists
- Verify write permissions
- Check disk space

### Slow processing
- Normal on CPU (5-10 fps)
- Consider GPU for faster processing
- Reduce video resolution
- Process shorter clips

### Out of memory
- Reduce video resolution
- Close other applications
- Process one video at a time

## 🎓 Example Workflow

```bash
# 1. Setup
cd Pipeline
mkdir ../test_videos ../video_results

# 2. Add your videos to test_videos/

# 3. Test on one video
python pipeline_video.py -i ../test_videos/sample.mp4

# 4. Check the output
# Open video_results/sample_segmented.mp4

# 5. If good, process all videos
python pipeline_video_batch.py \
  -i ../test_videos \
  -o ../video_results \
  --blend --blend-alpha 0.5

# 6. Results in video_results/
```

## 📺 Sample Output

The segmented video will show:
- **Class 0:** Color 1 (e.g., sky/background)
- **Class 1:** Color 2 (e.g., traversable terrain)
- **Class 2:** Color 3 (e.g., obstacles)
- **Class 3:** Color 4 (e.g., vegetation)

Colors are randomly generated but consistent within each video.

## 🚀 Ready to Process Videos!

```bash
# Quick start
cd Pipeline
python pipeline_video.py --input your_video.mp4 --blend
```

Your segmented video will be ready in minutes! 🎬
