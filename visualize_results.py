"""
Visualize model predictions on test data
Run this after training to see how the model performs
"""
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras

def load_model(model_path):
    """Load the trained model"""
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Train a model first using quick_train.py or train_model.py")
        return None
    
    model = keras.models.load_model(model_path)
    print(f"Loaded model from {model_path}")
    return model

def load_sample_images(dataset_path, num_samples=10, img_size=96):
    """Load a few sample images for visualization"""
    print(f"Loading sample images from {dataset_path}...")
    
    # Find train folders
    train_path = None
    for root, dirs, files in os.walk(dataset_path):
        if 'train_red' in dirs:
            train_path = root
            break
    
    if not train_path:
        print("Error: Could not find train_red folder")
        return None, None
    
    red_path = os.path.join(train_path, 'train_red')
    green_path = os.path.join(train_path, 'train_green')
    blue_path = os.path.join(train_path, 'train_blue')
    gt_path = os.path.join(train_path, 'train_gt')
    
    files = sorted([f for f in os.listdir(red_path) if f.endswith('.TIF')])[:num_samples]
    
    images = []
    labels = []
    
    for fname in files:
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
                labels.append((label, cloud_pct))
        except Exception as e:
            print(f"Error loading {fname}: {e}")
    
    return np.array(images), labels

def visualize_predictions(model, images, labels, save_path='predictions_viz.png'):
    """Visualize model predictions"""
    num_samples = len(images)
    
    # Get predictions
    predictions = model.predict(images)
    pred_labels = (predictions > 0.5).astype(int).flatten()
    
    # Create figure
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i in range(min(num_samples, 10)):
        axes[i].imshow(images[i])
        
        true_label, cloud_pct = labels[i]
        pred_label = pred_labels[i]
        confidence = predictions[i][0]
        
        true_str = "CLOUDY" if true_label == 1 else "CLEAR"
        pred_str = "CLOUDY" if pred_label == 1 else "CLEAR"
        
        # Color: green if correct, red if wrong
        color = 'green' if true_label == pred_label else 'red'
        
        title = f"True: {true_str} ({cloud_pct:.1%})\n"
        title += f"Pred: {pred_str} (conf: {confidence:.3f})"
        
        axes[i].set_title(title, color=color, fontsize=10, fontweight='bold')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to {save_path}")
    
    # Print summary
    correct = np.sum(pred_labels == [l[0] for l in labels])
    accuracy = correct / num_samples
    
    print(f"\nSample accuracy: {accuracy:.1%} ({correct}/{num_samples})")

def plot_confidence_distribution(model, images, labels, save_path='confidence_dist.png'):
    """Plot distribution of prediction confidences"""
    predictions = model.predict(images)
    true_labels = np.array([l[0] for l in labels])
    
    # Separate by correctness
    pred_labels = (predictions > 0.5).astype(int).flatten()
    correct_mask = pred_labels == true_labels
    
    correct_conf = predictions[correct_mask].flatten()
    incorrect_conf = predictions[~correct_mask].flatten()
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    ax1.hist(correct_conf, bins=20, alpha=0.7, label='Correct', color='green', edgecolor='black')
    ax1.hist(incorrect_conf, bins=20, alpha=0.7, label='Incorrect', color='red', edgecolor='black')
    ax1.axvline(0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
    ax1.set_xlabel('Prediction Confidence')
    ax1.set_ylabel('Count')
    ax1.set_title('Confidence Distribution')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Box plot
    data_to_plot = []
    labels_to_plot = []
    
    if len(correct_conf) > 0:
        data_to_plot.append(correct_conf)
        labels_to_plot.append('Correct')
    
    if len(incorrect_conf) > 0:
        data_to_plot.append(incorrect_conf)
        labels_to_plot.append('Incorrect')
    
    if data_to_plot:
        bp = ax2.boxplot(data_to_plot, labels=labels_to_plot, patch_artist=True)
        bp['boxes'][0].set_facecolor('lightgreen')
        if len(bp['boxes']) > 1:
            bp['boxes'][1].set_facecolor('lightcoral')
    
    ax2.axhline(0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
    ax2.set_ylabel('Prediction Confidence')
    ax2.set_title('Confidence by Correctness')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confidence distribution saved to {save_path}")

def main():
    print("="*60)
    print("CLOUD CLASSIFIER - RESULT VISUALIZATION")
    print("="*60)
    
    # Check for model
    model_path = 'model.h5' if os.path.exists('model.h5') else 'cloud_classifier.h5'
    
    model = load_model(model_path)
    if model is None:
        return
    
    # Get dataset path
    dataset_path = input("\nEnter dataset path: ").strip()
    
    if not os.path.exists(dataset_path):
        print(f"Error: Path does not exist: {dataset_path}")
        return
    
    # Load samples
    images, labels = load_sample_images(dataset_path, num_samples=10)
    
    if images is None:
        return
    
    # Visualize
    print("\nGenerating visualizations...")
    visualize_predictions(model, images, labels)
    plot_confidence_distribution(model, images, labels)
    
    print("\n" + "="*60)
    print("DONE!")
    print("="*60)
    print("\nGenerated files:")
    print("  - predictions_viz.png")
    print("  - confidence_dist.png")

if __name__ == "__main__":
    main()
