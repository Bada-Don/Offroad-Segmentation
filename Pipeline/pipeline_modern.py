"""
OFFSEG Pipeline - Modernized for Python 3.13+
Updated to work with current library versions
"""
import cv2
import sys
import numpy as np
import tensorflow as tf
import pandas as pd
from PIL import Image, ImageOps
import time
import logging
import torch
sys.path.insert(0, '.')
import argparse
torch.set_grad_enabled(False)
import os
from fast_pytorch_kmeans import KMeans

import lib.transform_cv2 as T
from lib.models import model_factory
from configs import cfg_factory

np.random.seed(123)
pal = np.random.randint(0, 256, (256, 3), dtype=np.uint8)

# Configuration - UPDATE THESE PATHS
img_path = 'test_images'  # Input images directory
final_path = 'test_results'  # Output results directory
dataset = '../Models/BiSeNet_RUGD/model_final.pth'  # Path to segmentation model
classification_model_path = '../Models/Classification/keras_model.h5'  # Path to classification model

# Device configuration - auto-detect GPU/CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def img_seg(im, net):
    """4-class image segmentation"""
    im_tensor = to_tensor(dict(im=im, lb=None))['im'].unsqueeze(0).to(device)
    out = net(im_tensor)[0].argmax(dim=1).squeeze().detach().cpu().numpy()
    pred = pal[out]
    out = cv2.cvtColor(out.astype('uint8'), cv2.COLOR_GRAY2BGR)
    return pred, out

def palette_lst(masked_img, n_classes=4):
    """K-means clustering for terrain classification"""
    height = masked_img.shape[0]
    width = masked_img.shape[1]
    h, w = int(height), int(width)
    masked_img = cv2.resize(masked_img, (w, h))
    data = pd.DataFrame(masked_img.reshape(-1, 3), columns=['R', 'G', 'B'], dtype=np.float32)
    
    # PyTorch-based K-means clustering
    torch_kmeans = KMeans(n_clusters=n_classes, mode='euclidean', verbose=0)
    input_tensor = torch.tensor(data.values, dtype=torch.float32)
    data['Cluster'] = torch_kmeans.fit_predict(input_tensor).cpu().numpy()
    palette = torch_kmeans.centroids.cpu().numpy()
    
    palette_list = []
    for color in palette:
        palette_list.append([[tuple(color)]])
    
    data['R_cluster'] = data['Cluster'].apply(lambda x: palette_list[x][0][0][0])
    data['G_cluster'] = data['Cluster'].apply(lambda x: palette_list[x][0][0][1])
    data['B_cluster'] = data['Cluster'].apply(lambda x: palette_list[x][0][0][2])
    
    img_c = data[['R_cluster', 'G_cluster', 'B_cluster']].values
    img_c = img_c.reshape(h, w, 3)
    
    img_lst = []
    for i in range(1, n_classes):
        j = img_c.copy()
        j[j != palette_list[i]] = 0
        img_lst.append(j)
    
    return img_lst

def trav_cut(img, lpool):
    """Extract traversable section from RGB image"""
    lpool[lpool != 1] = 255
    lpool = cv2.resize(lpool, (img.shape[1], img.shape[0]))
    dst = cv2.addWeighted(lpool, 1, img, 1, 0)
    h, w, c = img.shape
    
    # Append Alpha channel for BGRA
    image_bgra = np.concatenate([dst, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
    
    # Create mask where black pixels are True
    white = np.all(dst == [0, 0, 0], axis=-1)
    
    # Change Alpha to 0 for black pixels
    image_bgra[white, -1] = 0
    
    masked_img = cv2.cvtColor(image_bgra, cv2.COLOR_BGRA2BGR)
    return masked_img

def mask_pred(img_lst, model):
    """Mask prediction using classification model"""
    mask_class = []
    for i in img_lst:
        im = cv2.resize(i, (224, 224))
        im = np.reshape(im, (1, 224, 224, 3))
        im = np.asarray(im, dtype=np.float32)
        nim = (im / 127.0) - 1
        prediction = model.predict(nim, verbose=0)
        # Classes: 0=grass, 1=puddle, 2=dirt
        mask_class.append(np.argmax(prediction) + 4)
    return mask_class

def mask_comb(newpool, img_lst, mask_class):
    """Combine masks"""
    newpool = cv2.cvtColor(newpool.astype('float32'), cv2.COLOR_BGR2GRAY)
    for i in range(len(mask_class)):
        img = img_lst[i]
        ima = cv2.resize(img, (newpool.shape[1], newpool.shape[0]))
        ima = cv2.cvtColor(ima.astype('float32'), cv2.COLOR_BGR2GRAY)
        ima[ima > 0] = mask_class[i]
        bm = (mask_class[i] - ima) / mask_class[i]
        fp = np.multiply(newpool, bm)
        newpool = np.add(fp, ima)
        newpool = np.asarray(newpool, dtype=np.uint8)
    return newpool

def col_seg(image, pool, model):
    """Color segmentation pipeline"""
    travcut = trav_cut(image, pool)
    msk_img = palette_lst(travcut)
    predicts = mask_pred(msk_img, model)
    return msk_img, predicts

def main():
    # Parse arguments
    parse = argparse.ArgumentParser()
    parse.add_argument('--model', dest='model', type=str, default='bisenetv2')
    parse.add_argument('--weight-path', type=str, default=dataset)
    parse.add_argument('--img-path', type=str, default=img_path)
    parse.add_argument('--output-path', type=str, default=final_path)
    parse.add_argument('--classification-model', type=str, default=classification_model_path)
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
    
    # Load classification model
    print("Loading classification model...")
    try:
        # Custom objects to handle old model format
        custom_objects = {
            'DepthwiseConv2D': tf.keras.layers.DepthwiseConv2D
        }
        model = tf.keras.models.load_model(
            args.classification_model, 
            compile=False,
            custom_objects=custom_objects
        )
        print(f"✓ Classification model loaded from {args.classification_model}")
    except Exception as e:
        print(f"Warning: Could not load classification model with standard method: {e}")
        print("Attempting alternative loading method...")
        try:
            # Try loading with safe_mode=False for TF 2.16+
            model = tf.keras.models.load_model(
                args.classification_model,
                compile=False,
                safe_mode=False
            )
            print(f"✓ Classification model loaded (safe_mode=False)")
        except Exception as e2:
            print(f"Error: Could not load classification model: {e2}")
            print("The model may need to be re-saved with current TensorFlow version.")
            return
    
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
    print("-" * 50)
    
    # Process images
    for idx, img_name in enumerate(img_list):
        try:
            print(f"[{idx+1}/{len(img_list)}] Processing {img_name}...")
            
            # Read image
            image = cv2.imread(os.path.join(args.img_path, img_name))
            if image is None:
                print(f"  ✗ Failed to read image")
                continue
            
            # Convert BGR to RGB for processing
            im = image.copy()[:, :, ::-1]
            
            # Segmentation
            pred, pool = img_seg(im, net)
            
            # Save initial segmentation
            seg_output = os.path.join(args.output_path, f"seg_{img_name}")
            cv2.imwrite(seg_output, pred)
            
            # Color segmentation and classification
            pool1 = pool.copy()
            msk_img, predicts = col_seg(image, pool, model)
            
            # Combine masks
            final_pool = mask_comb(pool1, msk_img, predicts)
            
            # Save final result
            final_output = os.path.join(args.output_path, img_name)
            cv2.imwrite(final_output, pal[final_pool])
            
            print(f"  ✓ Saved to {final_output}")
            
        except Exception as e:
            print(f"  ✗ Error processing {img_name}: {e}")
            continue
    
    print("-" * 50)
    print(f"✓ Processing complete! Results saved to {args.output_path}")

if __name__ == "__main__":
    main()
