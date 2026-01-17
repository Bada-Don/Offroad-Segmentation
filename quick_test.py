"""
Quick test script to verify OFFSEG components
Tests individual components without requiring full pipeline
"""
import os
import sys

def test_model_files():
    """Test if model files exist and are readable"""
    print("Testing model files...")
    
    models = {
        'BiSeNet': 'Models/BiSeNet_RUGD/model_final.pth',
        'Classification': 'Models/Classification/keras_model.h5'
    }
    
    for name, path in models.items():
        if os.path.exists(path):
            size = os.path.getsize(path) / (1024 * 1024)
            print(f"  ✓ {name}: {size:.2f} MB")
        else:
            print(f"  ✗ {name}: NOT FOUND")
            return False
    return True

def test_config_files():
    """Test if config files are accessible"""
    print("\nTesting config files...")
    
    configs = [
        'Pipeline/configs/bisenetv1.py',
        'Pipeline/configs/bisenetv2.py',
        'Pipeline/configs/__init__.py'
    ]
    
    for config in configs:
        if os.path.exists(config):
            print(f"  ✓ {config}")
        else:
            print(f"  ✗ {config}")
            return False
    return True

def test_imports():
    """Test if required packages can be imported"""
    print("\nTesting package imports...")
    
    packages = [
        ('numpy', 'np'),
        ('cv2', 'cv2'),
        ('torch', 'torch'),
        ('tensorflow', 'tf'),
        ('pandas', 'pd'),
        ('PIL', 'PIL'),
        ('sklearn', 'sklearn'),
    ]
    
    success = True
    for pkg_name, import_name in packages:
        try:
            if import_name == 'np':
                import numpy as np
            elif import_name == 'cv2':
                import cv2
            elif import_name == 'torch':
                import torch
            elif import_name == 'tf':
                import tensorflow as tf
            elif import_name == 'pd':
                import pandas as pd
            elif import_name == 'PIL':
                import PIL
            elif import_name == 'sklearn':
                import sklearn
            print(f"  ✓ {pkg_name}")
        except ImportError as e:
            print(f"  ✗ {pkg_name}: {e}")
            success = False
    
    return success

def test_torch_model_load():
    """Test if PyTorch model can be loaded"""
    print("\nTesting PyTorch model loading...")
    
    try:
        import torch
        model_path = 'Models/BiSeNet_RUGD/model_final.pth'
        
        # Try to load model weights
        state_dict = torch.load(model_path, map_location='cpu')
        print(f"  ✓ Model loaded successfully")
        print(f"  ✓ Number of parameters: {len(state_dict)}")
        return True
    except Exception as e:
        print(f"  ✗ Failed to load model: {e}")
        return False

def test_tf_model_load():
    """Test if TensorFlow model can be loaded"""
    print("\nTesting TensorFlow model loading...")
    
    try:
        import tensorflow as tf
        model_path = 'Models/Classification/keras_model.h5'
        
        # Try multiple loading methods for compatibility
        try:
            # Method 1: Standard loading
            model = tf.keras.models.load_model(model_path, compile=False)
            print(f"  ✓ Model loaded successfully (standard method)")
        except Exception as e1:
            print(f"  ⚠ Standard loading failed, trying safe_mode=False...")
            try:
                # Method 2: With safe_mode=False (TF 2.16+)
                model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
                print(f"  ✓ Model loaded successfully (safe_mode=False)")
            except Exception as e2:
                print(f"  ✗ Failed to load model with both methods")
                print(f"    Error 1: {str(e1)[:100]}")
                print(f"    Error 2: {str(e2)[:100]}")
                return False
        
        print(f"  ✓ Input shape: {model.input_shape}")
        print(f"  ✓ Output shape: {model.output_shape}")
        return True
    except Exception as e:
        print(f"  ✗ Failed to load model: {e}")
        return False

def main():
    print("=" * 60)
    print("OFFSEG Quick Test")
    print("=" * 60)
    
    results = []
    
    # Test 1: Model files
    results.append(("Model Files", test_model_files()))
    
    # Test 2: Config files
    results.append(("Config Files", test_config_files()))
    
    # Test 3: Package imports
    results.append(("Package Imports", test_imports()))
    
    # Test 4: PyTorch model (only if torch is available)
    try:
        import torch
        results.append(("PyTorch Model", test_torch_model_load()))
    except ImportError:
        print("\nSkipping PyTorch model test (torch not installed)")
    
    # Test 5: TensorFlow model (only if tf is available)
    try:
        import tensorflow
        results.append(("TensorFlow Model", test_tf_model_load()))
    except ImportError:
        print("\nSkipping TensorFlow model test (tensorflow not installed)")
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary:")
    print("-" * 60)
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:.<40} {status}")
    
    all_passed = all(result[1] for result in results)
    print("=" * 60)
    
    if all_passed:
        print("✓ All tests passed! Ready to run pipeline.")
    else:
        print("⚠ Some tests failed. Check installation.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
