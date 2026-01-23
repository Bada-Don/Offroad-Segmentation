import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import cv2
import numpy as np
import os
import argparse

# --- CONFIGURATION ---
# UPDATED: Matches the new High-Res Training settings
BACKBONE_SIZE = "base" 
IMG_WIDTH = 896   # Changed from 476
IMG_HEIGHT = 518  # Changed from 266
# ---------------------

# 1. Define Model Architecture (UPDATED to match new training script)
class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW
        
        # Updated architecture with BatchNorm and 256 channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1), 
            nn.BatchNorm2d(256), 
            nn.GELU()
        )
        self.block = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, groups=256), nn.GELU(),
            nn.Conv2d(256, 128, 1), nn.GELU(),
        )
        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        # Reshape tokens back to image layout
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.classifier(x)

# 2. Color Palette for Visualization
COLORS = np.array([
    [0, 0, 0],       # Background
    [34, 139, 34],   # Trees (Green)
    [0, 255, 0],     # Bushes (Lime)
    [210, 180, 140], # Grass (Tan)
    [139, 90, 43],   # Dry Bushes (Brown)
    [128, 128, 0],   # Ground (Olive)
    [139, 69, 19],   # Logs (Dark Brown)
    [128, 128, 128], # Rocks (Gray)
    [160, 82, 45],   # Landscape (Sienna)
    [135, 206, 235]  # Sky (Blue)
], dtype=np.uint8)

def mask_to_color(mask):
    h, w = mask.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    for id, color in enumerate(COLORS):
        color_img[mask == id] = color
    return color_img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, required=True, help='Path to an image to test')
    parser.add_argument('--model_path', type=str, default='segmentation_head_best.pth')
    parser.add_argument('--output_path', type=str, default='prediction_result.png', help='Where to save the result')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on: {device}")

    # Load Backbone
    print("Loading Backbone...")
    backbone_archs = {"small": "vits14", "base": "vitb14_reg", "large": "vitl14_reg"}
    backbone = torch.hub.load("facebookresearch/dinov2", f"dinov2_{backbone_archs[BACKBONE_SIZE]}")
    backbone.eval().to(device)

    # Load Head
    print("Loading Segmentation Head...")
    # Get feature dim dynamically
    dummy = torch.randn(1, 3, IMG_HEIGHT, IMG_WIDTH).to(device)
    with torch.no_grad():
        feats = backbone.forward_features(dummy)["x_norm_patchtokens"]
    
    # Initialize head with new High-Res dimensions
    head = SegmentationHeadConvNeXt(feats.shape[2], 10, IMG_WIDTH//14, IMG_HEIGHT//14)
    
    try:
        head.load_state_dict(torch.load(args.model_path, map_location=device))
        print("Weights loaded successfully.")
    except Exception as e:
        print(f"\nERROR Loading weights: {e}")
        print("NOTE: This script expects the NEW High-Res model structure.")
        print("If you are trying to load the OLD Low-Res model, revert the code to the old class definition and resolution (476x266).")
        return

    head.eval().to(device)

    # Prepare Image
    original_img = cv2.imread(args.image_path)
    if original_img is None:
        print(f"Error: Could not open image at {args.image_path}")
        return
    
    # Resize for Model
    img_pil = Image.fromarray(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Inference
    print("Predicting...")
    with torch.no_grad():
        feats = backbone.forward_features(input_tensor)["x_norm_patchtokens"]
        preds = head(feats)
        # Upsample back to MODEL resolution first
        preds = F.interpolate(preds, size=(IMG_HEIGHT, IMG_WIDTH), mode="bilinear", align_corners=False)
        mask = torch.argmax(preds, dim=1).squeeze().cpu().numpy()

    # Visualization
    # Resize mask back to ORIGINAL image size for display
    mask_colored = mask_to_color(mask)
    # Convert RGB to BGR for OpenCV
    mask_colored_bgr = cv2.cvtColor(mask_colored, cv2.COLOR_RGB2BGR)
    
    mask_resized = cv2.resize(mask_colored_bgr, (original_img.shape[1], original_img.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    # Overlay
    alpha = 0.5
    overlay = cv2.addWeighted(original_img, 1-alpha, mask_resized, alpha, 0)

    # Save Result (Better for Colab than imshow)
    cv2.imwrite(args.output_path, overlay)
    print(f"Result saved to: {args.output_path}")

    # Attempt to show window (Only works on local machine, will skip on Colab)
    try:
        if os.environ.get('COLAB_GPU', False):
            print("Running in Colab: Check the output file, cannot open window.")
        else:
            cv2.imshow("Result", overlay)
            print("Press any key to close windows...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    except Exception:
        pass

if __name__ == "__main__":
    main()