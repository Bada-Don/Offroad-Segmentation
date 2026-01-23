import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import cv2
import numpy as np
import os
import argparse
from tqdm import tqdm

# ==========================================
# CONFIGURATION - HIGH RESOLUTION
# ==========================================
IMG_WIDTH = 896
IMG_HEIGHT = 518
BACKBONE_SIZE = "base"  # 'small', 'base', or 'large'

# Class definitions
CLASS_NAMES = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

# Colors for visualization
COLORS = np.array([
    [0, 0, 0],       # Background
    [34, 139, 34],   # Trees (Green)
    [0, 255, 0],     # Bushes (Lime)
    [210, 180, 140], # Grass (Tan)
    [139, 90, 43],   # Dry Bushes (Brown)
    [128, 128, 0],   # Ground Clutter (Olive)
    [139, 69, 19],   # Logs (Dark Brown)
    [128, 128, 128], # Rocks (Gray)
    [160, 82, 45],   # Landscape (Sienna)
    [135, 206, 235]  # Sky (Blue)
], dtype=np.uint8)

# ==========================================
# MODEL DEFINITION - CORRECT ARCHITECTURE
# ==========================================
class SegmentationHeadConvNeXt(nn.Module):
    """Segmentation head matching the checkpoint architecture"""
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW
        
        # Architecture matching segmentation_head_best.pth (256 channels, 3x3 kernels, BatchNorm)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        
        self.block = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, groups=256),  # Depthwise
            nn.GELU(),
            nn.Conv2d(256, 128, kernel_size=1),  # Pointwise (reduces to 128)
            nn.GELU(),
        )
        
        self.classifier = nn.Conv2d(128, out_channels, kernel_size=1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.classifier(x)

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def mask_to_color(mask):
    h, w = mask.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    for id, color in enumerate(COLORS):
        color_img[mask == id] = color
    return color_img

def compute_iou(pred_mask, true_mask, num_classes=10):
    iou_list = []
    for cls in range(num_classes):
        p = pred_mask == cls
        t = true_mask == cls
        
        intersection = (p & t).sum()
        union = (p | t).sum()
        
        if union == 0:
            iou_list.append(np.nan)
        else:
            iou_list.append(intersection / union)
    return iou_list

# ==========================================
# MAIN EXECUTION
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True, help='Path to folder containing "Color_Images"')
    parser.add_argument('--model_path', type=str, default='segmentation_head_best.pth', 
                        help='Path to model weights')
    parser.add_argument('--output_dir', type=str, default='Results')
    parser.add_argument('--save_all', action='store_true', help='Save visualization for ALL images')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'visuals'), exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running inference on: {device}")
    print(f"Using model: {args.model_path}")

    # 1. Load Model
    print("Loading DINOv2 Backbone...")
    backbone_archs = {"small": "vits14", "base": "vitb14_reg", "large": "vitl14_reg"}
    backbone = torch.hub.load("facebookresearch/dinov2", f"dinov2_{backbone_archs[BACKBONE_SIZE]}")
    backbone.eval().to(device)

    print(f"Loading High-Res Head from {args.model_path}...")
    # Get feature dimensions
    dummy = torch.randn(1, 3, IMG_HEIGHT, IMG_WIDTH).to(device)
    with torch.no_grad():
        feats = backbone.forward_features(dummy)["x_norm_patchtokens"]
    
    # Initialize head
    head = SegmentationHeadConvNeXt(feats.shape[2], 10, IMG_WIDTH//14, IMG_HEIGHT//14)
    
    # Load weights
    try:
        state_dict = torch.load(args.model_path, map_location=device)
        head.load_state_dict(state_dict)
        print("✓ Model loaded successfully!")
    except RuntimeError as e:
        print("\n❌ ERROR: Model architecture mismatch!")
        print(f"Make sure you're using the correct .pth file.")
        print(f"Details: {e}")
        return
        
    head.eval().to(device)

    # 2. Setup Data
    img_dir = os.path.join(args.data_path, 'Color_Images')
    mask_dir = os.path.join(args.data_path, 'Segmentation')
    
    has_masks = os.path.exists(mask_dir)
    if has_masks:
        print(f"✓ Ground Truth masks found. Will calculate IoU...")
    else:
        print("⚠ No masks found. Running in Prediction Mode only.")

    files = sorted(os.listdir(img_dir))
    valid_transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Metrics Storage
    total_ious = [[] for _ in range(10)]
    
    # 3. Inference Loop
    print(f"Processing {len(files)} images...")
    
    for i, fname in enumerate(tqdm(files)):
        if not fname.endswith(('.png', '.jpg', '.jpeg')): 
            continue

        # Load Image
        img_path = os.path.join(img_dir, fname)
        original_cv2 = cv2.imread(img_path)
        if original_cv2 is None:
            continue
            
        img_pil = Image.fromarray(cv2.cvtColor(original_cv2, cv2.COLOR_BGR2RGB))
        
        # Preprocess
        input_tensor = valid_transform(img_pil).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            feats = backbone.forward_features(input_tensor)["x_norm_patchtokens"]
            preds = head(feats)
            # Upsample to full resolution
            preds = F.interpolate(preds, size=(IMG_HEIGHT, IMG_WIDTH), mode="bilinear", align_corners=False)
            pred_mask = torch.argmax(preds, dim=1).squeeze().cpu().numpy()

        # Resize prediction back to original image size
        orig_h, orig_w = original_cv2.shape[:2]
        pred_mask_resized = cv2.resize(pred_mask.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        # Calculate IoU if masks exist
        if has_masks:
            mask_path = os.path.join(mask_dir, fname)
            if os.path.exists(mask_path):
                gt_mask = np.array(Image.open(mask_path))
                gt_mapped = np.zeros_like(gt_mask, dtype=np.uint8)
                value_map = {0:0, 100:1, 200:2, 300:3, 500:4, 550:5, 700:6, 800:7, 7100:8, 10000:9}
                for k, v in value_map.items():
                    gt_mapped[gt_mask == k] = v
                
                ious = compute_iou(pred_mask_resized, gt_mapped)
                for cls_idx, iou in enumerate(ious):
                    if not np.isnan(iou):
                        total_ious[cls_idx].append(iou)

        # Save Visualizations
        if args.save_all or i % 50 == 0:
            color_pred = mask_to_color(pred_mask_resized)
            color_pred_bgr = cv2.cvtColor(color_pred, cv2.COLOR_RGB2BGR)
            
            # Overlay
            alpha = 0.5
            overlay = cv2.addWeighted(original_cv2, 1-alpha, color_pred_bgr, alpha, 0)
            
            # Stack: Original, Overlay, Prediction
            combined = np.hstack([original_cv2, overlay, color_pred_bgr])
            
            save_path = os.path.join(args.output_dir, 'visuals', f"comparison_{fname}")
            cv2.imwrite(save_path, combined)

    # 4. Report Results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    if has_masks:
        final_ious = []
        print(f"{'Class Name':<20} | {'IoU Score':<10}")
        print("-" * 35)
        for cls_idx, iou_list in enumerate(total_ious):
            if iou_list:
                mean_iou = np.mean(iou_list)
                final_ious.append(mean_iou)
                print(f"{CLASS_NAMES[cls_idx]:<20} | {mean_iou:.4f}")
            else:
                print(f"{CLASS_NAMES[cls_idx]:<20} | N/A")
        
        print("-" * 35)
        mean_iou_overall = np.mean(final_ious)
        print(f"{'MEAN IoU':<20} | {mean_iou_overall:.4f}")
        
        # Save to text file
        with open(os.path.join(args.output_dir, 'metrics.txt'), 'w') as f:
            f.write("Offroad Segmentation - Evaluation Metrics\n")
            f.write("="*50 + "\n\n")
            f.write(f"Mean IoU: {mean_iou_overall:.4f}\n\n")
            f.write("Per-Class IoU:\n")
            for cls_idx, iou_list in enumerate(total_ious):
                if iou_list:
                    f.write(f"{CLASS_NAMES[cls_idx]:<20}: {np.mean(iou_list):.4f}\n")
    
    print("\n✓ Done! Results saved to:", args.output_dir)
    print(f"  - Metrics: {os.path.join(args.output_dir, 'metrics.txt')}")
    print(f"  - Visuals: {os.path.join(args.output_dir, 'visuals')}")

if __name__ == "__main__":
    main()
