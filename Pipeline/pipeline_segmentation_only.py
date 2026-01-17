"""
OFFSEG Pipeline - Segmentation Only (No Classification)
Works with Python 3.13 and modern TensorFlow
Skips terrain classification step due to model compatibility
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

# Configuration - UPDATE THESE PATHS
img_path = 'test_images'  # Input images directory
final_path = 'test_results'  # Output results directory
dataset = '../Models/BiSeNet_RUGD/model_final.pth'  # Path to segmentation model

# Device configuration - auto-detect GPU/CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def img_seg(im, net):
    """4-class image segmentation"""
    im_tensor = to_tensor(dict(im=im, lb=None))['im'].unsqueeze(0).to(device)
    out = net(im_tensor)[0].argmax(dim=1).squeeze().detach().cpu().numpy()
    pred = pal[out]
    out_gray = out.astype('uint8')
    return pred, out_gray

def main():
    # Parse arguments
    parse = argparse.ArgumentParser(description='OFFSEG Segmentation (No Classification)')
    parse.add_argument('--model', dest='model', type=str, default='bisenetv2')
    parse.add_argument('--weight-path', type=str, default=dataset)
    parse.add_argument('--img-path', type=str, default=img_path)
    parse.add_argument('--output-path', type=str, default=final_path)
    args = parse.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_path, exist_ok=True)
    
    # Check if input directory exists
    if not os.path.exists(args.img_path):
        print(f"Error: Input directory '{args.img_path}' not found!")
        print("Please create the directory and add test images.")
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
        print(f"✓ Segmentation model loaded from {args.weight_path}")
    except Exception as e:
        print(f"Error loading segmentation model: {e}")
        return
    
    # Setup tensor transformation
    global to_tensor
    to_tensor = T.ToTensor(
        mean=(0.3257, 0.3690, 0.3223),  # RGB mean
        std=(0.2112, 0.2148, 0.2115),   # RGB std
    )
    
    # Get image list
    img_list = sorted([f for f in os.listdir(args.img_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    if len(img_list) == 0:
        print(f"No images found in {args.img_path}")
        return
    
    print(f"\nProcessing {len(img_list)} images...")
    print("Note: Running segmentation only (classification model skipped)")
    print("-" * 60)
    
    # Process images
    start_time = time.time()
    for idx, img_name in enumerate(img_list):
        try:
            img_start = time.time()
            print(f"[{idx+1}/{len(img_list)}] Processing {img_name}...", end=' ')
            
            # Read image
            image = cv2.imread(os.path.join(args.img_path, img_name))
            if image is None:
                print("✗ Failed to read")
                continue
            
            # Convert BGR to RGB for processing
            im = image.copy()[:, :, ::-1]
            
            # Segmentation
            pred, out_gray = img_seg(im, net)
            
            # Save colored segmentation
            output_path = os.path.join(args.output_path, img_name)
            cv2.imwrite(output_path, pred)
            
            # Also save grayscale mask
            mask_path = os.path.join(args.output_path, f"mask_{img_name}")
            cv2.imwrite(mask_path, out_gray)
            
            img_time = time.time() - img_start
            print(f"✓ ({img_time:.2f}s)")
            
        except Exception as e:
            print(f"✗ Error: {e}")
            continue
    
    total_time = time.time() - start_time
    print("-" * 60)
    print(f"✓ Processing complete!")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Average: {total_time/len(img_list):.2f}s per image")
    print(f"  Results saved to: {args.output_path}")
    print()
    print("Output files:")
    print("  <filename> - Colored segmentation mask")
    print("  mask_<filename> - Grayscale class labels (0-3)")

if __name__ == "__main__":
    main()
