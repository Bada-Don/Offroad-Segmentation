# Performance Optimization Tips

## Current Performance ✅
- **Device:** NVIDIA GeForce GTX 1650 (4GB VRAM)
- **Speed:** 4.9 fps (8x faster than CPU!)
- **Time:** 64 seconds for 5.37s video

## Why Not 15-30 fps?

The GTX 1650 is an entry-level GPU with limited VRAM (4GB). The theoretical 15-30 fps is for higher-end GPUs like RTX 3060/4060 with 8-12GB VRAM.

**Your performance is excellent for this GPU!** 🎉

## Further Optimization Options

### 1. Reduce Input Resolution (Fastest)

Process at lower resolution for even faster speeds:

```bash
# Resize video to 720p (faster processing)
ffmpeg -i input.mp4 -vf scale=1280:720 input_720p.mp4
python pipeline_video.py --input input_720p.mp4

# Or 480p (very fast)
ffmpeg -i input.mp4 -vf scale=854:480 input_480p.mp4
python pipeline_video.py --input input_480p.mp4
```

**Expected improvement:**
- 1080p → 720p: ~2x faster (8-10 fps)
- 1080p → 480p: ~4x faster (15-20 fps)

### 2. Batch Processing

Process multiple videos efficiently:

```bash
python pipeline_video_batch.py --input-dir ../videos --output-dir ../results
```

The GPU stays warm between videos, improving overall throughput.

### 3. Use BiSeNetV1 (Slightly Faster)

BiSeNetV1 is marginally faster than V2:

```bash
python pipeline_video.py --input video.mp4 --model bisenetv1
```

**Expected improvement:** ~5-10% faster

### 4. Mixed Precision (Advanced)

For RTX series GPUs (not GTX 1650), you could use mixed precision training. Not applicable here.

## Performance by Resolution

| Resolution | GTX 1650 Speed | Processing Time (5s video) |
|------------|----------------|---------------------------|
| 1920x1080 | 4.9 fps | 64 seconds |
| 1280x720 | ~8-10 fps | ~30-40 seconds |
| 854x480 | ~15-20 fps | ~15-20 seconds |

## Recommended Workflow

### For Real-time Analysis
```bash
# Reduce resolution first
ffmpeg -i input.mp4 -vf scale=1280:720 input_720p.mp4
python pipeline_video.py --input input_720p.mp4
```

### For Best Quality
```bash
# Use full resolution (current setup)
python pipeline_video.py --input input.mp4
```

### For Batch Processing
```bash
# Process multiple videos overnight
python pipeline_video_batch.py -i ../videos -o ../results
```

## GPU Utilization Tips

### Check GPU Usage
```bash
# In another terminal, monitor GPU
nvidia-smi -l 1
```

You should see:
- GPU Utilization: 80-100%
- Memory Usage: ~3-4GB / 4GB
- Temperature: 60-80°C

### If GPU Usage is Low

1. **Close other GPU applications** (browsers with hardware acceleration, games, etc.)
2. **Update NVIDIA drivers** to latest version
3. **Check power settings** - ensure "High Performance" mode

## Comparison with Other GPUs

| GPU | VRAM | Expected Speed | Time (5s video) |
|-----|------|----------------|-----------------|
| GTX 1650 (yours) | 4GB | 4-6 fps | ~60-80s |
| RTX 3060 | 12GB | 15-20 fps | ~15-25s |
| RTX 4060 | 8GB | 20-25 fps | ~12-20s |
| RTX 4090 | 24GB | 30-40 fps | ~8-12s |

**Your GTX 1650 is performing as expected!** ✅

## Bottom Line

You've achieved an **8x speedup** with GPU acceleration:
- ✅ CPU: 8.5 minutes → GPU: 1 minute
- ✅ 0.6 fps → 4.9 fps
- ✅ Perfect for your GTX 1650

For even faster processing, reduce video resolution to 720p or 480p.

## Quick Commands

```bash
# Current (best quality)
python pipeline_video.py --input video.mp4

# Faster (720p)
ffmpeg -i video.mp4 -vf scale=1280:720 video_720p.mp4
python pipeline_video.py --input video_720p.mp4

# Fastest (480p)
ffmpeg -i video.mp4 -vf scale=854:480 video_480p.mp4
python pipeline_video.py --input video_480p.mp4

# Monitor GPU
nvidia-smi -l 1
```

Great job getting GPU acceleration working! 🚀
