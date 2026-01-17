"""
OFFSEG Video Pipeline - Process videos frame by frame
Works with Python 3.13 and modern libraries
"""
import cv2
import sys
import numpy as np
import time
import torch
sys.path.insert(0, '.')
import argparse
torch.set_grad_enabled(False)
import os

import lib.transform_cv2 as T
from lib.models import model_factory
from configs import cfg_factory

np.random.seed(123)
pal = np.random.randint(0, 256, (256, 3), dtype=np.uint8)

# Device configuration - auto-detect GPU/CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def img_seg(im, net, to_tensor):
    """4-class image segmentation"""
    im_tensor = to_tensor(dict(im=im, lb=None))['im'].unsqueeze(0).to(device)
    out = net(im_tensor)[0].argmax(dim=1).squeeze().detach().cpu().numpy()
    pred = pal[out]
    return pred

def process_video(video_path, output_path, net, to_tensor, args):
    """Process video frame by frame"""
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return False
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\nVideo properties:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {total_frames/fps:.2f}s")
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"Error: Could not create output video {output_path}")
        cap.release()
        return False
    
    # Process frames
    print(f"\nProcessing video...")
    print("-" * 60)
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Convert BGR to RGB for processing
            im = frame[:, :, ::-1]
            
            # Segmentation
            pred = img_seg(im, net, to_tensor)
            
            # Optionally blend with original
            if args.blend:
                alpha = args.blend_alpha
                pred = cv2.addWeighted(frame, alpha, pred, 1-alpha, 0)
            
            # Write frame
            out.write(pred)
            
            # Progress update
            if frame_count % 30 == 0 or frame_count == total_frames:
                elapsed = time.time() - start_time
                fps_actual = frame_count / elapsed
                eta = (total_frames - frame_count) / fps_actual if fps_actual > 0 else 0
                progress = (frame_count / total_frames) * 100
                
                print(f"  Frame {frame_count}/{total_frames} ({progress:.1f}%) | "
                      f"{fps_actual:.1f} fps | ETA: {eta:.1f}s", end='\r')
    
    except KeyboardInterrupt:
        print("\n\n⚠ Processing interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        out.release()
        
        total_time = time.time() - start_time
        print(f"\n{'-' * 60}")
        print(f"✓ Processed {frame_count} frames in {total_time:.2f}s")
        print(f"  Average: {total_time/frame_count:.3f}s per frame ({frame_count/total_time:.1f} fps)")
        print(f"  Output saved to: {output_path}")
    
    return True

def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description='OFFSEG Video Segmentation')
    parser.add_argument('--model', type=str, default='bisenetv2', 
                       choices=['bisenetv1', 'bisenetv2'],
                       help='Model architecture')
    parser.add_argument('--weight-path', type=str, 
                       default='../Models/BiSeNet_RUGD/model_final.pth',
                       help='Path to model weights')
    parser.add_argument('--input', '-i', type=str, required=True,
                       help='Input video path')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output video path (default: input_segmented.mp4)')
    parser.add_argument('--blend', action='store_true',
                       help='Blend segmentation with original video')
    parser.add_argument('--blend-alpha', type=float, default=0.5,
                       help='Blending alpha (0=segmentation only, 1=original only)')
    args = parser.parse_args()
    
    # Set output path
    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_segmented.mp4"
    
    # Check input exists
    if not os.path.exists(args.input):
        print(f"Error: Input video not found: {args.input}")
        return
    
    # Load configuration
    cfg = cfg_factory[args.model]
    
    # Load segmentation model
    print("Loading segmentation model...")
    try:
        net = model_factory[cfg.model_type](4)
        net.load_state_dict(torch.load(args.weight_path, map_location=device))
        net.eval()
        net.to(device)
        print(f"✓ Model loaded from {args.weight_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Setup tensor transformation
    to_tensor = T.ToTensor(
        mean=(0.3257, 0.3690, 0.3223),  # RGB mean
        std=(0.2112, 0.2148, 0.2115),   # RGB std
    )
    
    # Process video
    success = process_video(args.input, args.output, net, to_tensor, args)
    
    if success:
        print("\n✓ Video processing complete!")
        if args.blend:
            print(f"  Mode: Blended (alpha={args.blend_alpha})")
        else:
            print(f"  Mode: Segmentation only")

if __name__ == "__main__":
    main()
