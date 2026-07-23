"""
Cloud Classification Model for Satellite Images
Uses 38-Cloud dataset (Landsat 8) to train a binary classifier
"""
import os
import numpy as np
import pandas as pd
from PIL import Image
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class CloudClassifier:
    def __init__(self, image_size=(128, 128)):
        self.image_size = image_size
        self.model = None
        
    def load_and_preprocess_data(self, dataset_path, max_samples=500):
        """
        Load images and create labels based on cloud masks
        For 38-Cloud: If mask has significant white pixels (clouds), label as CLOUDY
        """
        print("Loading dataset...")
        
        # 38-Cloud structure: train_red, train_green, train_blue, train_nir folders
        # and corresponding gt (ground truth) masks
        images = []
        labels = []
        
        # Find the actual path structure
        train_path = None
        for root, dirs, files in os.walk(dataset_path):
            if 'train_red' in dirs:
                train_path = root
                break
        
        if not train_path:
            raise ValueError(f"Could not find train_red folder in {dataset_path}")
        
        red_path = os.path.join(train_path, 'train_red')
        green_path = os.path.join(train_path, 'train_green')
        blue_path = os.path.join(train_path, 'train_blue')
        gt_path = os.path.join(train_path, 'train_gt')
        
        # Get list of image files
        red_files = sorted([f for f in os.listdir(red_path) if f.endswith('.TIF')])[:max_samples]
        
        print(f"Processing {len(red_files)} images...")
        
        for idx, filename in enumerate(red_files):
            if idx % 50 == 0:
                print(f"Processed {idx}/{len(red_files)} images")
            
            try:
                # Load RGB channels
                red = np.array(Image.open(os.path.join(red_path, filename)))
                green = np.array(Image.open(os.path.join(green_path, filename)))
                blue = np.array(Image.open(os.path.join(blue_path, filename)))
                
                # Create RGB image
                rgb_image = np.stack([red, green, blue], axis=-1)
                
                # Resize image
                img_pil = Image.fromarray(rgb_image.astype(np.uint8))
                img_resized = img_pil.resize(self.image_size)
                img_array = np.array(img_resized) / 255.0  # Normalize to [0, 1]
                
                # Load ground truth mask
                mask_filename = filename.replace('_red', '_fixedmask')
                mask_path_full = os.path.join(gt_path, mask_filename)
                
                if os.path.exists(mask_path_full):
                    mask = np.array(Image.open(mask_path_full))
                    # Calculate cloud percentage (white pixels in mask)
                    cloud_percentage = np.sum(mask > 127) / mask.size
                    
                    # Label as CLOUDY if more than 20% of image has clouds
                    label = 1 if cloud_percentage > 0.2 else 0
                    
                    images.append(img_array)
                    labels.append(label)
                    
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
        
        print(f"Loaded {len(images)} images successfully")
        print(f"Cloud samples: {sum(labels)}, Clear samples: {len(labels) - sum(labels)}")
        
        return np.array(images), np.array(labels)
    
    def build_model(self):
        """
        Build a lightweight CNN for cloud classification
        Optimized for satellite deployment (small size)
        """
        model = keras.Sequential([
            # First conv block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*self.image_size, 3)),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Second conv block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Third conv block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=15, batch_size=32):
        """Train the model"""
        print("Training model...")
        
        # Use class weights to handle imbalance if present
        neg_count = np.sum(y_train == 0)
        pos_count = np.sum(y_train == 1)
        total = len(y_train)
        
        class_weight = {
            0: total / (2 * neg_count),
            1: total / (2 * pos_count)
        }
        
        print(f"Class weights: {class_weight}")
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weight,
            verbose=1
        )
        
        return history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model and return metrics"""
        print("\nEvaluating model...")
        
        # Predictions
        y_pred_prob = self.model.predict(X_test)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_pred_prob.flatten()
        }
    
    def measure_inference_time(self, X_test, num_samples=100):
        """Measure average inference time per image"""
        print("\nMeasuring inference time...")
        
        # Warm up
        _ = self.model.predict(X_test[:5])
        
        # Measure
        sample_indices = np.random.choice(len(X_test), min(num_samples, len(X_test)), replace=False)
        times = []
        
        for idx in sample_indices:
            img = X_test[idx:idx+1]
            start = time.time()
            _ = self.model.predict(img, verbose=0)
            end = time.time()
            times.append((end - start) * 1000)  # Convert to milliseconds
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        return avg_time, std_time
    
    def save_model(self, filepath='cloud_classifier.h5'):
        """Save the trained model"""
        self.model.save(filepath)
        
        # Get model size
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        return size_mb
    
    def plot_confusion_matrix(self, cm, filepath='confusion_matrix.png'):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['CLEAR', 'CLOUDY'],
                    yticklabels=['CLEAR', 'CLOUDY'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {filepath}")


def main():
    # Initialize classifier
    classifier = CloudClassifier(image_size=(128, 128))
    
    # Load data - use subset for faster training
    dataset_path = input("Enter path to 38-Cloud dataset: ").strip()
    
    X, y = classifier.load_and_preprocess_data(dataset_path, max_samples=500)
    
    # Split data: 70% train, 15% validation, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"\nDataset split:")
    print(f"Train: {len(X_train)} samples")
    print(f"Validation: {len(X_val)} samples")
    print(f"Test: {len(X_test)} samples")
    
    # Build and train model
    classifier.build_model()
    classifier.model.summary()
    
    history = classifier.train(X_train, y_train, X_val, y_val, epochs=15)
    
    # Evaluate on test set
    results = classifier.evaluate(X_test, y_test)
    
    print("\n" + "="*50)
    print("TEST SET RESULTS")
    print("="*50)
    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"\nConfusion Matrix:")
    print(results['confusion_matrix'])
    
    # Save confusion matrix plot
    classifier.plot_confusion_matrix(results['confusion_matrix'])
    
    # Save model and get size
    model_size = classifier.save_model('cloud_classifier.h5')
    print(f"\nModel size: {model_size:.2f} MB")
    
    # Measure inference time
    avg_time, std_time = classifier.measure_inference_time(X_test)
    print(f"Average inference time: {avg_time:.2f} ± {std_time:.2f} ms")
    
    # Find misclassified examples
    print("\n" + "="*50)
    print("MISCLASSIFIED EXAMPLES")
    print("="*50)
    
    misclassified_indices = np.where(results['predictions'] != y_test)[0]
    print(f"Total misclassified: {len(misclassified_indices)}")
    
    # Save a few examples
    if len(misclassified_indices) > 0:
        num_examples = min(3, len(misclassified_indices))
        example_indices = np.random.choice(misclassified_indices, num_examples, replace=False)
        
        fig, axes = plt.subplots(1, num_examples, figsize=(15, 5))
        if num_examples == 1:
            axes = [axes]
        
        for i, idx in enumerate(example_indices):
            axes[i].imshow(X_test[idx])
            true_label = "CLOUDY" if y_test[idx] == 1 else "CLEAR"
            pred_label = "CLOUDY" if results['predictions'][idx] == 1 else "CLEAR"
            confidence = results['probabilities'][idx] if results['predictions'][idx] == 1 else 1 - results['probabilities'][idx]
            
            axes[i].set_title(f"True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2f}")
            axes[i].axis('off')
            
            print(f"\nExample {i+1}:")
            print(f"  True label: {true_label}")
            print(f"  Predicted: {pred_label}")
            print(f"  Confidence: {confidence:.2f}")
        
        plt.tight_layout()
        plt.savefig('misclassified_examples.png', dpi=300, bbox_inches='tight')
        print("\nMisclassified examples saved to misclassified_examples.png")
    
    # Save results to file
    with open('results.txt', 'w') as f:
        f.write("CLOUD CLASSIFICATION MODEL RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write(f"Dataset: 38-Cloud (Landsat 8)\n")
        f.write(f"Model: Lightweight CNN\n")
        f.write(f"Image size: {classifier.image_size}\n\n")
        f.write(f"Accuracy:  {results['accuracy']:.4f}\n")
        f.write(f"Precision: {results['precision']:.4f}\n")
        f.write(f"Recall:    {results['recall']:.4f}\n\n")
        f.write(f"Confusion Matrix:\n")
        f.write(f"{results['confusion_matrix']}\n\n")
        f.write(f"Model size: {model_size:.2f} MB\n")
        f.write(f"Inference time: {avg_time:.2f} ± {std_time:.2f} ms\n")
    
    print("\nResults saved to results.txt")


if __name__ == "__main__":
    main()
