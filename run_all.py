"""
End-to-end pipeline: Download -> Check -> Train -> Evaluate
"""
import os
import subprocess
import sys

def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    
    result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
    
    if result.returncode != 0:
        print(f"\n❌ Failed: {description}")
        return False
    
    print(f"\n✓ Completed: {description}")
    return True

def main():
    print("SATELLITE CLOUD CLASSIFICATION - END-TO-END PIPELINE")
    print("="*60)
    
    # Step 1: Install dependencies
    print("\n1. Installing dependencies...")
    if not run_command("python -m pip install -r requirements.txt", "Install packages"):
        print("\nContinuing anyway - packages might already be installed")
    
    # Step 2: Download data
    print("\n2. Download dataset")
    print("Running: python download_data.py")
    print("\nNote: This will use kagglehub to download 38-Cloud dataset")
    print("The path will be printed - save it for the next step!")
    
    try:
        subprocess.run(["python", "download_data.py"], check=True)
    except subprocess.CalledProcessError:
        print("\n⚠️  Download failed or was skipped")
        print("You can download manually later")
    
    # Step 3: Get dataset path
    print("\n3. Enter dataset path")
    dataset_path = input("Enter the path where data was downloaded: ").strip()
    
    if dataset_path and os.path.exists(dataset_path):
        # Check data
        print("\nVerifying dataset structure...")
        subprocess.run(["python", "check_data.py", dataset_path])
        
        # Train model
        print("\n4. Train model")
        choice = input("\nUse quick training (faster, fewer samples)? [y/n]: ").lower()
        
        if choice == 'y':
            print("\nRunning quick_train.py...")
            print("This will use 300 samples and train for 10 epochs")
            # Pass the path via stdin
            process = subprocess.Popen(
                ["python", "quick_train.py"],
                stdin=subprocess.PIPE,
                text=True
            )
            process.communicate(input=dataset_path + "\n")
        else:
            print("\nRunning train_model.py...")
            print("This will use 500 samples and train for 15 epochs")
            process = subprocess.Popen(
                ["python", "train_model.py"],
                stdin=subprocess.PIPE,
                text=True
            )
            process.communicate(input=dataset_path + "\n")
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETE!")
        print("="*60)
        print("\nGenerated files:")
        print("  - model.h5 or cloud_classifier.h5 (trained model)")
        print("  - confusion_matrix.png (if using full training)")
        print("  - results.txt (if using full training)")
        print("\nNext steps:")
        print("  1. Review the metrics in results.txt or terminal output")
        print("  2. Check confusion_matrix.png for visualization")
        print("  3. Update REPORT.md with your specific results")
        
    else:
        print("\n⚠️  Invalid path or data not found")
        print("\nManual steps:")
        print("  1. Run: python download_data.py")
        print("  2. Run: python check_data.py <path>")
        print("  3. Run: python quick_train.py or python train_model.py")

if __name__ == "__main__":
    main()
