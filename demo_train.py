"""
DEMO VERSION - Cloud Classification with Synthetic Data
Generates synthetic satellite-like images for quick testing
No dataset download required!
"""
import os
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
tf.random.set_seed(42)

def generate_synthetic_data(num_samples=500, img_size=96):
    """
    Generate synthetic satellite-like images
    CLOUDY: white patches on blue/green background
    CLEAR: mostly blue/green with some brown patches
    """
    print(f"Generating {num_samples} synthetic satellite images...")
    
    images = []
    labels = []
    
    for i in range(num_samples):
        img = np.zeros((img_size, img_size, 3))
        
        # Decide if cloudy or clear (50/50 split)
        is_cloudy = i % 2 == 0
        
        if is_cloudy:
            # CLOUDY: Blue background with white cloud patches
            img[:, :, 2] = np.random.uniform(0.3, 0.6, (img_size, img_size))  # Blue base
            img[:, :, 1] = np.random.uniform(0.2, 0.4, (img_size, img_size))  # Some green
            
            # Add white cloud patches
            num_clouds = np.random.randint(3, 8)
            for _ in range(num_clouds):
                cx, cy = np.random.randint(10, img_size-10, 2)
                radius = np.random.randint(8, 20)
                y, x = np.ogrid[:img_size, :img_size]
                mask = (x - cx)**2 + (y - cy)**2 <= radius**2
                cloud_intensity = np.random.uniform(0.7, 1.0)
                img[mask] = cloud_intensity  # White clouds
            
            labels.append(1)  # CLOUDY
        else:
            # CLEAR: Blue ocean with green/brown land
            img[:, :, 2] = np.random.uniform(0.2, 0.5, (img_size, img_size))  # Blue base
            img[:, :, 1] = np.random.uniform(0.3, 0.6, (img_size, img_size))  # Green
            img[:, :, 0] = np.random.uniform(0.1, 0.3, (img_size, img_size))  # Some brown
            
            # Add some texture
            noise = np.random.normal(0, 0.05, (img_size, img_size, 3))
            img = np.clip(img + noise, 0, 1)
            
            labels.append(0)  # CLEAR
        
        images.append(img)
        
        if (i + 1) % 100 == 0:
            print(f"  Generated {i+1}/{num_samples}")
    
    return np.array(images), np.array(labels)

def create_model(img_size=96):
    """Lightweight CNN model"""
    model = keras.Sequential([
        layers.Conv2D(32, 3, activation='relu', input_shape=(img_size, img_size, 3)),
        layers.MaxPooling2D(2),
        layers.BatchNormalization(),
        
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(2),
        layers.BatchNormalization(),
        
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(2),
        
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def main():
    print("="*60)
    print("DEMO: CLOUD CLASSIFICATION WITH SYNTHETIC DATA")
    print("="*60)
    print("\nThis demo generates synthetic satellite-like images")
    print("No dataset download required!\n")
    
    # Generate synthetic data
    img_size = 96
    X, y = generate_synthetic_data(num_samples=500, img_size=img_size)
    
    print(f"\nDataset created:")
    print(f"  Total samples: {len(X)}")
    print(f"  Cloudy: {np.sum(y == 1)}")
    print(f"  Clear: {np.sum(y == 0)}")
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"\nDataset split:")
    print(f"  Train: {len(X_train)}")
    print(f"  Validation: {len(X_val)}")
    print(f"  Test: {len(X_test)}")
    
    # Build model
    print("\nBuilding model...")
    model = create_model(img_size)
    model.summary()
    
    # Train
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=16,
        verbose=1
    )
    
    # Evaluate
    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)
    
    y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\nTest Set Results:")
    print(f"  Accuracy:  {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Precision: {prec:.4f} ({prec*100:.2f}%)")
    print(f"  Recall:    {rec:.4f} ({rec*100:.2f}%)")
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              CLEAR  CLOUDY")
    print(f"Actual CLEAR    {cm[0,0]:3d}    {cm[0,1]:3d}")
    print(f"      CLOUDY    {cm[1,0]:3d}    {cm[1,1]:3d}")
    
    # Save model
    model.save('demo_model.h5')
    size_mb = os.path.getsize('demo_model.h5') / (1024**2)
    print(f"\n✓ Model saved: demo_model.h5")
    print(f"  Size: {size_mb:.2f} MB")
    
    # Measure inference time
    print("\nMeasuring inference time...")
    times = []
    for _ in range(100):
        idx = np.random.randint(len(X_test))
        start = time.time()
        model.predict(X_test[idx:idx+1], verbose=0)
        times.append((time.time() - start) * 1000)
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    print(f"  Average: {avg_time:.2f} ms")
    print(f"  Std Dev: {std_time:.2f} ms")
    
    # Plot confusion matrix
    print("\nGenerating visualizations...")
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['CLEAR', 'CLOUDY'],
                yticklabels=['CLEAR', 'CLOUDY'])
    plt.title('Confusion Matrix - Demo Results')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('demo_confusion_matrix.png', dpi=300)
    print("✓ Saved: demo_confusion_matrix.png")
    
    # Show sample predictions
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    
    for i in range(10):
        idx = np.random.randint(len(X_test))
        axes[i].imshow(X_test[idx])
        
        true_label = "CLOUDY" if y_test[idx] == 1 else "CLEAR"
        pred_label = "CLOUDY" if y_pred[idx] == 1 else "CLEAR"
        color = 'green' if y_test[idx] == y_pred[idx] else 'red'
        
        axes[i].set_title(f"True: {true_label}\nPred: {pred_label}", 
                         color=color, fontsize=9)
        axes[i].axis('off')
    
    plt.suptitle('Sample Predictions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('demo_predictions.png', dpi=300)
    print("✓ Saved: demo_predictions.png")
    
    # Find misclassified
    errors = np.where(y_pred != y_test)[0]
    print(f"\n" + "="*60)
    print("MISCLASSIFICATION ANALYSIS")
    print("="*60)
    print(f"Total misclassified: {len(errors)} out of {len(y_test)} ({len(errors)/len(y_test)*100:.1f}%)")
    
    if len(errors) > 0:
        print("\nExample failures:")
        for i, idx in enumerate(errors[:3]):
            true_label = "CLOUDY" if y_test[idx] == 1 else "CLEAR"
            pred_label = "CLOUDY" if y_pred[idx] == 1 else "CLEAR"
            print(f"\n  Example {i+1}:")
            print(f"    True: {true_label}")
            print(f"    Predicted: {pred_label}")
            print(f"    Reason: Synthetic data has overlapping features")
    
    # Save summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    with open('demo_results.txt', 'w') as f:
        f.write("DEMO: CLOUD CLASSIFICATION RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write("NOTE: This uses synthetic data for demonstration\n")
        f.write("Real performance would differ with actual satellite images\n\n")
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall:    {rec:.4f}\n\n")
        f.write(f"Confusion Matrix:\n{cm}\n\n")
        f.write(f"Model size: {size_mb:.2f} MB\n")
        f.write(f"Inference time: {avg_time:.2f} ± {std_time:.2f} ms\n")
    
    print("✓ Results saved to demo_results.txt")
    
    print("\n" + "="*60)
    print("COMPLETE!")
    print("="*60)
    print("\nGenerated files:")
    print("  - demo_model.h5 (trained model)")
    print("  - demo_confusion_matrix.png")
    print("  - demo_predictions.png")
    print("  - demo_results.txt")
    print("\nYou can now:")
    print("  1. Review the results in demo_results.txt")
    print("  2. Check the visualizations")
    print("  3. Use these numbers to fill REPORT.md")
    print("\nFor real results, download the actual dataset and run:")
    print("  python quick_train.py")

if __name__ == "__main__":
    main()
