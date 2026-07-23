"""
Helper script to verify the dataset structure
"""
import os
import sys

def check_dataset(path):
    """Check if dataset is properly downloaded"""
    print(f"Checking dataset at: {path}")
    print("-" * 50)
    
    if not os.path.exists(path):
        print(f"ERROR: Path does not exist: {path}")
        return False
    
    # Look for train folders
    train_path = None
    for root, dirs, files in os.walk(path):
        if 'train_red' in dirs:
            train_path = root
            break
    
    if not train_path:
        print("ERROR: Could not find train_red folder")
        print(f"\nContents of {path}:")
        for item in os.listdir(path):
            print(f"  - {item}")
        return False
    
    print(f"✓ Found data at: {train_path}\n")
    
    # Check each required folder
    folders = ['train_red', 'train_green', 'train_blue', 'train_nir', 'train_gt']
    for folder in folders:
        folder_path = os.path.join(train_path, folder)
        if os.path.exists(folder_path):
            num_files = len([f for f in os.listdir(folder_path) if f.endswith('.TIF')])
            print(f"✓ {folder}: {num_files} files")
        else:
            print(f"✗ {folder}: NOT FOUND")
    
    # Check test folders too
    print("\nTest set:")
    test_folders = ['test_red', 'test_green', 'test_blue', 'test_nir']
    for folder in test_folders:
        folder_path = os.path.join(train_path, folder)
        if os.path.exists(folder_path):
            num_files = len([f for f in os.listdir(folder_path) if f.endswith('.TIF')])
            print(f"✓ {folder}: {num_files} files")
    
    return True

if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = input("Enter dataset path: ").strip()
    
    check_dataset(path)
