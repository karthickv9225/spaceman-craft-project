# 🛰️ Satellite Cloud Classification Model

**Mission**: Build a machine learning model that helps satellites decide which images are worth sending back to Earth.

**Problem**: Satellites capture more images than they can transmit due to limited bandwidth. Many images are covered by clouds and scientifically useless. By classifying images on-board as CLOUDY or CLEAR, satellites can save precious bandwidth.

**Solution**: A lightweight CNN trained on the 38-Cloud dataset (Landsat 8) to perform binary classification in <30ms per image.

---

## 🚀 Quick Start (3 Steps)

```bash
# 1. Test installation
python test_installation.py

# 2. Download data (note the path!)
python download_data.py

# 3. Train model
python quick_train.py
```

That's it! You'll get metrics, model size, and inference time.

---

## 📚 Documentation

- **[USAGE_GUIDE.md](USAGE_GUIDE.md)** - Detailed step-by-step instructions
- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Visual diagrams and system design
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Complete project overview
- **[SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md)** - Pre-submission checklist
- **[REPORT.md](REPORT.md)** - Report template (fill after training)

---

## 📋 Full Setup Instructions

### Prerequisites
- Python 3.11+
- ~5 GB free disk space
- Internet connection for dataset download

### Installation

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Test installation
python test_installation.py
```

### Download Dataset

```bash
# Downloads 38-Cloud dataset via kagglehub
python download_data.py

# Verify structure (optional)
python check_data.py <path_from_above>
```

### Train Model

**Option A: Quick Training** (Recommended for first run)
```bash
python quick_train.py
```
- 300 images, 10 epochs
- ~5-10 minutes
- Good for testing

**Option B: Full Training**
```bash
python train_model.py
```
- 500 images, 15 epochs
- ~15-20 minutes
- Generates visualizations

**Option C: Automated Pipeline**
```bash
python run_all.py
```
- Interactive guide through all steps

---

## 📊 What You Get

### Metrics
- ✅ Accuracy, Precision, Recall
- ✅ Confusion Matrix
- ✅ Model Size (MB)
- ✅ Inference Time (ms)
- ✅ Misclassified examples with analysis

### Files Generated
```
model.h5                    # Trained model
confusion_matrix.png        # Visual results
misclassified_examples.png  # Failure cases
results.txt                 # All metrics
```

### Expected Performance
- Accuracy: 85-92%
- Precision: 80-95%
- Recall: 75-90%
- Model Size: 2-4 MB
- Inference: 10-30 ms

---

## 🏗️ Architecture

**Lightweight CNN** optimized for satellite deployment:

```
Input (96×96 RGB)
    ↓
Conv2D (32) + MaxPool + BatchNorm
    ↓
Conv2D (64) + MaxPool + BatchNorm
    ↓
Conv2D (64) + MaxPool
    ↓
Dense (64) + Dropout (0.5)
    ↓
Output (Sigmoid) → CLEAR or CLOUDY
```

**Design Goals**:
- Small size (<5 MB) for on-satellite storage
- Fast inference (<30 ms) for real-time decisions
- High precision to minimize bandwidth waste

---

## 📦 Dataset: 38-Cloud (Landsat 8)

- **Source**: Kaggle via kagglehub
- **Content**: Satellite images with cloud masks
- **Bands**: Red, Green, Blue (RGB)
- **Labels**: CLOUDY (>20% clouds) or CLEAR (≤20%)
- **Samples**: 300-500 (subset for speed)
- **Size**: Images resized to 96×96 or 128×128

---

## 🎯 Completing the Assignment

1. **Train your model** (quick_train.py or train_model.py)
2. **Record results** (accuracy, precision, recall, size, time)
3. **Fill REPORT.md** with your specific numbers
4. **Generate PDF** (optional):
   ```bash
   python generate_pdf_report.py
   ```
5. **Submit**: Code + REPORT + README

---

## 💡 The Critical Question

**Which mistake is worse?**
- **False Positive** (send cloudy): Wastes bandwidth ❌❌
- **False Negative** (discard clear): Misses data ❌

**Answer**: False positives are worse in satellite applications.

**Why**: 
- Bandwidth is extremely limited and cannot be recovered
- Cloudy images have zero scientific value
- Clear images can be captured on next orbit pass
- Wasting bandwidth is a permanent loss

**Impact**: Could tune model to favor precision (fewer false positives) over recall.

See [REPORT.md](REPORT.md) for detailed analysis.

---

## 🔧 Troubleshooting

### Packages won't install
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Can't find dataset folders
```bash
python check_data.py <your_dataset_path>
```

### Out of memory
- Use `quick_train.py` (fewer samples)
- Reduce batch size in code
- Close other applications

### TensorFlow warnings
- Most CPU optimization warnings can be ignored
- As long as training starts, you're fine

---

## 📁 Project Structure

```
.
├── README.md                     # This file
├── USAGE_GUIDE.md               # Detailed guide
├── ARCHITECTURE.md              # System design
├── REPORT.md                    # Fill with results
├── requirements.txt             # Dependencies
│
├── test_installation.py         # Test setup
├── download_data.py            # Get dataset
├── check_data.py               # Verify data
│
├── quick_train.py              # Fast training
├── train_model.py              # Full training
├── run_all.py                  # Automated pipeline
│
└── generate_pdf_report.py      # Create PDF
```

---

## 🤖 AI Tools Declaration

This project was developed with **Kiro AI** assistance for:
- Project structure and organization
- Boilerplate code generation
- Dataset loading pipeline
- Model architecture implementation
- Metrics calculation and visualization
- Documentation and templates

**All code has been reviewed and is fully understood.**

---

## 📖 Learn More

- [Detailed Usage Guide](USAGE_GUIDE.md) - Step-by-step instructions
- [Architecture Overview](ARCHITECTURE.md) - Visual diagrams and design
- [Project Summary](PROJECT_SUMMARY.md) - Complete overview
- [Submission Checklist](SUBMISSION_CHECKLIST.md) - Pre-submission guide

---

## 🎓 Key Concepts

- **Binary Classification**: Two classes (CLOUDY vs CLEAR)
- **CNN**: Convolutional Neural Network for image analysis
- **Precision vs Recall**: Trade-off between bandwidth and completeness
- **Sigmoid**: Output probability between 0 and 1
- **Threshold**: >0.5 = CLOUDY, ≤0.5 = CLEAR

---

## ✨ Next Steps

1. ✅ Run `test_installation.py`
2. ✅ Run `download_data.py`
3. ✅ Run `quick_train.py` or `train_model.py`
4. ✅ Fill in `REPORT.md`
5. ✅ Generate PDF (optional)
6. ✅ Submit!

**Good luck! 🛰️☁️**

---

## 📞 Need Help?

Check the troubleshooting sections in:
- This README (above)
- [USAGE_GUIDE.md](USAGE_GUIDE.md)
- Code comments (extensively documented)

Most issues are solved by:
1. Running `test_installation.py`
2. Checking `check_data.py` output
3. Using `quick_train.py` instead of `train_model.py`
