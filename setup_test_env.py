"""
Setup test environment for OFFSEG
Creates necessary directories and checks configuration
"""
import os
import sys

def create_directories():
    """Create test directories"""
    dirs = ['test_images', 'test_results']
    
    print("Creating test directories...")
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"  ✓ {d}/")
    
    return True

def check_models():
    """Verify model files exist"""
    print("\nChecking model files...")
    
    models = {
        'BiSeNet RUGD': 'Models/BiSeNet_RUGD/model_final.pth',
        'Classification': 'Models/Classification/keras_model.h5'
    }
    
    all_exist = True
    for name, path in models.items():
        if os.path.exists(path):
            size = os.path.getsize(path) / (1024 * 1024)
            print(f"  ✓ {name}: {size:.2f} MB")
        else:
            print(f"  ✗ {name}: NOT FOUND at {path}")
            all_exist = False
    
    return all_exist

def check_test_images():
    """Check if test images exist"""
    print("\nChecking test images...")
    
    if not os.path.exists('test_images'):
        print("  ⚠ test_images/ directory not found")
        return False
    
    images = [f for f in os.listdir('test_images') 
              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    if len(images) == 0:
        print("  ⚠ No images found in test_images/")
        print("  → Please add some test images to test_images/ directory")
        return False
    else:
        print(f"  ✓ Found {len(images)} test images")
        for img in images[:5]:  # Show first 5
            print(f"    - {img}")
        if len(images) > 5:
            print(f"    ... and {len(images) - 5} more")
        return True

def create_readme():
    """Create a README in test_images"""
    readme_path = 'test_images/README.txt'
    if not os.path.exists(readme_path):
        with open(readme_path, 'w') as f:
            f.write("Place your test images here\n")
            f.write("=" * 40 + "\n\n")
            f.write("Supported formats: .png, .jpg, .jpeg, .bmp\n")
            f.write("Recommended: Off-road driving images\n\n")
            f.write("The pipeline will:\n")
            f.write("1. Segment the image into 4 classes\n")
            f.write("2. Identify traversable terrain\n")
            f.write("3. Classify surface types (grass, dirt, puddle)\n")
            f.write("4. Generate colored segmentation masks\n\n")
            f.write("Results will be saved to test_results/\n")
        print(f"\n  ✓ Created {readme_path}")

def main():
    print("=" * 60)
    print("OFFSEG Test Environment Setup")
    print("=" * 60)
    print()
    
    # Create directories
    create_directories()
    
    # Create README
    create_readme()
    
    # Check models
    models_ok = check_models()
    
    # Check test images
    images_ok = check_test_images()
    
    print("\n" + "=" * 60)
    print("Setup Summary:")
    print("-" * 60)
    
    if models_ok:
        print("✓ Model files: OK")
    else:
        print("✗ Model files: MISSING")
        print("  → Download from: https://drive.google.com/drive/folders/1a-DDJ0C6Q4Vfl5100pGQIbMCekD4xpV2")
    
    if images_ok:
        print("✓ Test images: OK")
    else:
        print("⚠ Test images: NONE")
        print("  → Add images to test_images/ directory")
    
    print("=" * 60)
    
    if models_ok and images_ok:
        print("\n✓ Ready to run! Execute:")
        print("  cd Pipeline")
        print("  python pipeline_modern.py")
    elif models_ok:
        print("\n⚠ Add test images to test_images/ then run:")
        print("  cd Pipeline")
        print("  python pipeline_modern.py")
    else:
        print("\n⚠ Download model files first, then add test images")
    
    print()

if __name__ == "__main__":
    main()
