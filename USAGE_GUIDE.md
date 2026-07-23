# Usage Guide - Satellite Cloud Classification

## Quick Start (Recommended)

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Download dataset
python download_data.py

# Check data structure (optional)
python check_data.py <path_from_previous_step>

# Train model (fast version)
python quick_train.py
```

## Alternative: Automated Pipeline

```bash
python run_all.py
```

This will guide you through all steps interactively.

## Training Options

### Option 1: Quick Training (Recommended for testing)
```bash
python quick_train.py
```
- Uses 300 images
- Trains for 10 epochs
- Takes ~5-10 minutes
- Good for initial testing

### Option 2: Full Training
```bash
python train_model.py
```
- Uses 500 images
- Trains for 15 epochs
- Takes ~15-20 minutes
- Generates detailed visualizations
- Creates confusion matrix plots
- Saves misclassified examples

## Understanding the Output

### Metrics Explained

**Accuracy**: Overall correctness = (TP + TN) / Total
- How many predictions were correct

**Precision**: TP / (TP + FP)
- Of images marked CLOUDY, how many actually were cloudy
- Important for bandwidth efficiency

**Recall**: TP / (TP + FN)  
- Of actually cloudy images, how many did we catch
- Important for not wasting storage on unusable images

**Confusion Matrix**:
```
                Predicted
              CLEAR  CLOUDY
Actual CLEAR    TN      FP    <- False Positive: waste bandwidth
      CLOUDY    FN      TP    <- False Negative: miss clouds
```

### Key Files Generated

- `model.h5` or `cloud_classifier.h5` - Your trained model
- `confusion_matrix.png` - Visual representation of results
- `misclassified_examples.png` - Examples where model failed
- `results.txt` - Complete metrics summary

## Typical Results to Expect

With 300-500 training samples, you should see:
- Accuracy: 85-92%
- Precision: 80-95%
- Recall: 75-90%
- Model size: 2-4 MB
- Inference time: 10-30 ms per image

## Completing the Report

After training:

1. Open `REPORT.md`
2. Fill in the actual metrics from your results
3. Add the 3 misclassified examples with analysis
4. The "which mistake is worse" section is already written
5. Review and adjust based on your specific results

## Troubleshooting

### "Could not find train_red folder"
- Run `check_data.py` to see what was downloaded
- The dataset might be in a subdirectory
- Look for folders named `train_red`, `train_green`, etc.

### "Out of memory" error
- Reduce `max_samples` in the training script
- Try `quick_train.py` instead of `train_model.py`
- Use a smaller `img_size` (e.g., 64 instead of 96)

### Download is very slow
- The 38-Cloud dataset is ~16GB total
- You don't need all of it - the script only uses first 300-500 images
- Consider downloading manually and pointing to extracted folder

### Tensorflow warnings
- Most TF warnings about CPU optimization can be ignored
- As long as training starts, you're fine

## Customization

### Adjust cloud threshold
In `train_model.py` or `quick_train.py`, change:
```python
label = 1 if cloud_percentage > 0.2 else 0  # Change 0.2 to 0.3 or 0.1
```

### Change model architecture
In the `create_model()` or `build_model()` function:
- Add more layers: more capacity, slower, larger file
- Remove layers: faster, smaller, might lose accuracy
- Change filter sizes: affects pattern detection

### Adjust precision/recall trade-off
After training, change the threshold:
```python
y_pred = (model.predict(X_test) > 0.3).astype(int)  # Lower = more conservative
```

## Next Steps

1. **Train your model** using one of the methods above
2. **Record your results** - accuracy, precision, recall, model size, inference time
3. **Analyze failures** - look at misclassified examples and explain why
4. **Update REPORT.md** with your specific numbers
5. **Answer the critical question** - already done, but review and adjust if needed

## Questions?

The code is extensively commented. Key concepts:

- **Binary classification**: Two classes (CLOUDY=1, CLEAR=0)
- **CNN**: Learns spatial patterns like cloud textures
- **Sigmoid activation**: Outputs probability between 0 and 1
- **Threshold at 0.5**: >0.5 = CLOUDY, <0.5 = CLEAR
- **Stratified split**: Maintains class balance in train/val/test

Good luck! 🛰️
