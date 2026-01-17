"""
OFFSEG Batch Video Pipeline - Process multiple videos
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
import glob

import lib.transform_cv2 as T
from lib.models import model_factory
from configs import cfg_factory

np.random.seed(123)
pal = np.random.randint(0, 256, (256, 3), dtype=np.uint8)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def img_seg(im, net, to_tensor):
    """4-class image segmentation"""
    im_tensor = to_tensor(dict(im=im, lb=None))['im'].unsqueeze(0).to(device)
    out = net(im_tensor)[0].argmax(dim=1).squeeze().detach().cpu().numpy()
    pred = pal[out]
    return pred

def process_video(video_path, output_path, net, to_tensor, blend=False, blend_alpha=0.5):
    """Process single video"""
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "Could not open video"
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        cap.release()
        return False, "Could not create output video"
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            im = frame[:, :, ::-1]
            pred = img_seg(im, net, to_tensor)
            
            if blend:
                pred = cv2.addWeighted(frame, blend_alpha, pred, 1-blend_alpha, 0)
            
            out.write(pred)
            
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"    {progress:.1f}%", end='\r')
    
    except Exception as e:
        cap.release()
        out.release()
        return False, str(e)
    
    finally:
        cap.release()
        out.release()
    
    total_time = time.time() - start_time
    return True, f"{frame_count} frames in {total_time:.1f}s ({frame_count/total_time:.1f} fps)"

def main():
    parser = argparse.ArgumentParser(description='OFFSEG Batch Video Processing')
    parser.add_argument('--model', type=str, default='bisenetv2')
    parser.add_argument('--weight-path', type=str, 
                       default='../Models/BiSeNet_RUGD/model_final.pth')
    parser.add_argument('--input-dir', '-i', type=str, required=True,
                       help='Directory containing videos')
    parser.add_argument('--output-dir', '-o', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--pattern', type=str, default='*.mp4',
                       help='File pattern (e.g., *.mp4, *.avi)')
    parser.add_argument('--blend', action='store_true')
    parser.add_argument('--blend-alpha', type=float, default=0.5)
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Find videos
    pattern = os.path.join(args.input_dir, args.pattern)
    videos = glob.glob(pattern)
    
    if len(videos) == 0:
        print(f"No videos found matching: {pattern}")
        return
    
    print(f"Found {len(videos)} videos")
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    cfg = cfg_factory[args.model]
    net = model_factory[cfg.model_type](4)
    net.load_state_dict(torch.load(args.weight_path, map_location=device))
    net.eval()
    net.to(device)
    print("✓ Model loaded\n")
    
    to_tensor = T.ToTensor(
        mean=(0.3257, 0.3690, 0.3223),
        std=(0.2112, 0.2148, 0.2115),
    )
    
    # Process videos
    print("=" * 60)
    results = []
    
    for idx, video_path in enumerate(videos):
        video_name = os.path.basename(video_path)
        output_name = os.path.splitext(video_name)[0] + '_segmented.mp4'
        output_path = os.path.join(args.output_dir, output_name)
        
        print(f"[{idx+1}/{len(videos)}] {video_name}")
        
        success, message = process_video(
            video_path, output_path, net, to_tensor, 
            args.blend, args.blend_alpha
        )
        
        if success:
            print(f"  ✓ {message}")
            results.append((video_name, "Success", message))
        else:
            print(f"  ✗ {message}")
            results.append((video_name, "Failed", message))
        
        print()
    
    # Summary
    print("=" * 60)
    print("Summary:")
    print("-" * 60)
    successful = sum(1 for r in results if r[1] == "Success")
    print(f"Processed: {successful}/{len(videos)} videos")
    print(f"Output directory: {args.output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
