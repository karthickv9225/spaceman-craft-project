"""
Simplified training script for quick experimentation
Uses a smaller subset of data and simpler preprocessing
"""
import os
import numpy as np
from PIL import Image
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
tf.random.set_seed(42)

def load_data_simple(dataset_path, max_samples=200, img_size=96):
    """Simplified data loading"""
    print("Loading data...")
    
    # Find train folders
    train_path = None
    for root, dirs, files in os.walk(dataset_path):
        if 'train_red' in dirs:
            train_path = root
            break
    
    if not train_path:
        print(f"Searching in: {dataset_path}")
        print("Available directories:", os.listdir(dataset_path))
        raise ValueError("Could not find train_red folder")
    
    print(f"Found data at: {train_path}")
    
    red_path = os.path.join(train_path, 'train_red')
    green_path = os.path.join(train_path, 'train_green')
    blue_path = os.path.join(train_path, 'train_blue')
    gt_path = os.path.join(train_path, 'train_gt')
    
    files = sorted([f for f in os.listdir(red_path) if f.endswith('.TIF')])[:max_samples]
    print(f"Processing {len(files)} images...")
    
    images, labels = [], []
    
    for i, fname in enumerate(files):
        try:
            # Load RGB
            r = np.array(Image.open(os.path.join(red_path, fname)))
            g = np.array(Image.open(os.path.join(green_path, fname)))
            b = np.array(Image.open(os.path.join(blue_path, fname)))
            
            rgb = np.stack([r, g, b], axis=-1)
            rgb = Image.fromarray(rgb.astype(np.uint8)).resize((img_size, img_size))
            rgb = np.array(rgb) / 255.0
            
            # Load mask and create label
            mask_fname = fname.replace('_red', '_fixedmask')
            mask_path = os.path.join(gt_path, mask_fname)
            
            if os.path.exists(mask_path):
                mask = np.array(Image.open(mask_path))
                cloud_pct = np.sum(mask > 127) / mask.size
                label = 1 if cloud_pct > 0.2 else 0
                
                images.append(rgb)
                labels.append(label)
                
                if (i + 1) % 50 == 0:
                    print(f"  {i+1}/{len(files)} done")
        except Exception as e:
            print(f"Error with {fname}: {e}")
    
    X = np.array(images)
    y = np.array(labels)
    
    print(f"Loaded {len(X)} images")
    print(f"Cloudy: {np.sum(y)}, Clear: {len(y) - np.sum(y)}")
    
    return X, y

def create_model(img_size=96):
    """Simple CNN model"""
    model = keras.Sequential([
        layers.Conv2D(32, 3, activation='relu', input_shape=(img_size, img_size, 3)),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    # Load data
    dataset_path = input("Dataset path: ").strip()
    X, y = load_data_simple(dataset_path, max_samples=300, img_size=96)
    
    # Split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"\nTrain: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Train
    model = create_model(96)
    print("\nTraining...")
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=16, verbose=1)
    
    # Evaluate
    print("\nEvaluating...")
    y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\nAccuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    
    # Model size
    model.save('model.h5')
    size_mb = os.path.getsize('model.h5') / (1024**2)
    print(f"\nModel size: {size_mb:.2f} MB")
    
    # Inference time
    times = []
    for _ in range(50):
        idx = np.random.randint(len(X_test))
        start = time.time()
        model.predict(X_test[idx:idx+1], verbose=0)
        times.append((time.time() - start) * 1000)
    
    print(f"Inference: {np.mean(times):.2f} ms ± {np.std(times):.2f} ms")
    
    # Errors
    errors = np.where(y_pred != y_test)[0]
    print(f"\nMisclassified: {len(errors)}")
    if len(errors) > 0:
        for i in errors[:3]:
            print(f"  True: {'CLOUDY' if y_test[i]==1 else 'CLEAR'}, "
                  f"Pred: {'CLOUDY' if y_pred[i]==1 else 'CLEAR'}")
