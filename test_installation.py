"""
Test script to verify all dependencies are installed correctly
Run this before training to catch issues early
"""

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    print("-" * 50)
    
    packages = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'sklearn': 'scikit-learn',
        'tensorflow': 'tensorflow',
        'PIL': 'pillow',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'kagglehub': 'kagglehub'
    }
    
    results = {}
    for pkg, pip_name in packages.items():
        try:
            __import__(pkg)
            results[pip_name] = True
            print(f"✓ {pip_name:20} OK")
        except ImportError as e:
            results[pip_name] = False
            print(f"✗ {pip_name:20} MISSING - {e}")
    
    return results

def test_tensorflow():
    """Test TensorFlow specific functionality"""
    print("\n" + "="*50)
    print("Testing TensorFlow...")
    print("-" * 50)
    
    try:
        import tensorflow as tf
        print(f"TensorFlow version: {tf.__version__}")
        
        # Test if GPU is available
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✓ GPU available: {len(gpus)} device(s)")
            for gpu in gpus:
                print(f"  - {gpu}")
        else:
            print("⚠ No GPU found - will use CPU (slower but works)")
        
        # Test basic operation
        x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        y = tf.constant([[1.0], [1.0]])
        result = tf.matmul(x, y)
        print("✓ TensorFlow operations work")
        
        return True
    except Exception as e:
        print(f"✗ TensorFlow test failed: {e}")
        return False

def test_image_processing():
    """Test image processing capabilities"""
    print("\n" + "="*50)
    print("Testing image processing...")
    print("-" * 50)
    
    try:
        from PIL import Image
        import numpy as np
        
        # Create a simple test image
        img_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        
        # Test resize
        img_resized = img.resize((50, 50))
        
        # Test convert to array
        arr = np.array(img_resized)
        
        print(f"✓ Created test image: {img.size}")
        print(f"✓ Resized to: {img_resized.size}")
        print(f"✓ Converted to array: {arr.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Image processing test failed: {e}")
        return False

def test_model_creation():
    """Test if a simple model can be created"""
    print("\n" + "="*50)
    print("Testing model creation...")
    print("-" * 50)
    
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
        
        model = keras.Sequential([
            layers.Conv2D(16, 3, activation='relu', input_shape=(32, 32, 3)),
            layers.MaxPooling2D(2),
            layers.Flatten(),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy')
        
        print("✓ Model created successfully")
        print(f"  Parameters: {model.count_params():,}")
        
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False

def check_disk_space():
    """Check available disk space"""
    print("\n" + "="*50)
    print("Checking disk space...")
    print("-" * 50)
    
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        
        gb = 1024 ** 3
        print(f"Total: {total / gb:.1f} GB")
        print(f"Used:  {used / gb:.1f} GB")
        print(f"Free:  {free / gb:.1f} GB")
        
        if free / gb < 5:
            print("⚠ Warning: Less than 5 GB free - may not be enough for dataset")
        else:
            print("✓ Sufficient disk space")
        
        return True
    except Exception as e:
        print(f"⚠ Could not check disk space: {e}")
        return True  # Don't fail on this

def main():
    """Run all tests"""
    print("\n" + "="*50)
    print("INSTALLATION TEST SUITE")
    print("="*50 + "\n")
    
    all_pass = True
    
    # Test imports
    import_results = test_imports()
    if not all(import_results.values()):
        all_pass = False
        print("\n⚠ Some packages are missing!")
        print("\nInstall missing packages with:")
        print("  python -m pip install -r requirements.txt")
    
    # Test TensorFlow
    if import_results.get('tensorflow', False):
        if not test_tensorflow():
            all_pass = False
    
    # Test image processing
    if import_results.get('pillow', False):
        if not test_image_processing():
            all_pass = False
    
    # Test model creation
    if import_results.get('tensorflow', False):
        if not test_model_creation():
            all_pass = False
    
    # Check disk space
    check_disk_space()
    
    # Final summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    
    if all_pass and all(import_results.values()):
        print("✓ All tests passed!")
        print("\nYou're ready to train the model:")
        print("  python quick_train.py")
        print("  OR")
        print("  python train_model.py")
    else:
        print("✗ Some tests failed")
        print("\nPlease fix the issues above before training")
        print("\nCommon fixes:")
        print("  1. Install missing packages: python -m pip install -r requirements.txt")
        print("  2. Upgrade pip: python -m pip install --upgrade pip")
        print("  3. Try in a virtual environment if issues persist")
    
    return all_pass

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
