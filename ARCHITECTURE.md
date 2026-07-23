# System Architecture

## Overall Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                     SATELLITE CLOUD CLASSIFIER                   │
└─────────────────────────────────────────────────────────────────┘

1. DATA ACQUISITION
   ┌──────────────┐
   │  38-Cloud    │  (Kaggle Dataset)
   │  Dataset     │  - Landsat 8 images
   └──────┬───────┘  - RGB + NIR bands
          │          - Ground truth masks
          ▼
   ┌──────────────┐
   │ download_    │
   │ data.py      │
   └──────┬───────┘
          │
          ▼

2. DATA LOADING & PREPROCESSING
   ┌──────────────────────────────────────┐
   │ Load RGB channels (Red+Green+Blue)   │
   │ Resize to 96×96 or 128×128          │
   │ Normalize to [0, 1]                  │
   │ Load ground truth mask               │
   │ Calculate cloud percentage           │
   │ Label: CLOUDY (1) if >20%, else (0)  │
   └──────────────┬───────────────────────┘
                  │
                  ▼

3. DATA SPLITTING
   ┌─────────────────────────────────────┐
   │  Train (70%) │ Val (15%) │ Test (15%) │
   └───────┬──────────────────────────────┘
           │
           ▼

4. MODEL TRAINING
   ┌────────────────────────────────────────┐
   │         CNN Architecture               │
   │  ┌──────────────────────────────────┐ │
   │  │ Input: 96×96×3 RGB Image         │ │
   │  └────────────┬─────────────────────┘ │
   │               ▼                        │
   │  ┌──────────────────────────────────┐ │
   │  │ Conv2D (32 filters, 3×3)         │ │
   │  │ MaxPool2D (2×2)                  │ │
   │  │ BatchNorm                         │ │
   │  └────────────┬─────────────────────┘ │
   │               ▼                        │
   │  ┌──────────────────────────────────┐ │
   │  │ Conv2D (64 filters, 3×3)         │ │
   │  │ MaxPool2D (2×2)                  │ │
   │  │ BatchNorm                         │ │
   │  └────────────┬─────────────────────┘ │
   │               ▼                        │
   │  ┌──────────────────────────────────┐ │
   │  │ Conv2D (64 filters, 3×3)         │ │
   │  │ MaxPool2D (2×2)                  │ │
   │  └────────────┬─────────────────────┘ │
   │               ▼                        │
   │  ┌──────────────────────────────────┐ │
   │  │ Flatten                           │ │
   │  │ Dense (64 units, ReLU)           │ │
   │  │ Dropout (0.5)                    │ │
   │  │ Dense (1 unit, Sigmoid)          │ │
   │  └────────────┬─────────────────────┘ │
   │               ▼                        │
   │  Output: Probability [0, 1]           │
   │  >0.5 → CLOUDY, ≤0.5 → CLEAR        │
   └────────────────────────────────────────┘
           │
           ▼

5. EVALUATION
   ┌─────────────────────────────────────┐
   │ • Accuracy, Precision, Recall       │
   │ • Confusion Matrix                  │
   │ • Model Size (MB)                   │
   │ • Inference Time (ms)               │
   │ • Failure Analysis                  │
   └─────────────────────────────────────┘
           │
           ▼

6. DEPLOYMENT (Conceptual)
   ┌─────────────────────────────────────┐
   │         On-Satellite Use             │
   │  ┌───────────────────────────────┐  │
   │  │ 1. Capture image               │  │
   │  │ 2. Preprocess to 96×96        │  │
   │  │ 3. Run model (~20ms)           │  │
   │  │ 4. Get prediction              │  │
   │  │ 5. If CLEAR → Queue for downlink│  │
   │  │    If CLOUDY → Discard          │  │
   │  └───────────────────────────────┘  │
   └─────────────────────────────────────┘
```

## Decision Logic

```
                    ┌─────────────┐
                    │ New Image   │
                    └──────┬──────┘
                           │
                           ▼
                 ┌─────────────────┐
                 │ Preprocess      │
                 │ (Resize, Norm)  │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ CNN Model       │
                 │ (Inference)     │
                 └────────┬────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │ Probability Score     │
              │ (0.0 to 1.0)         │
              └───────┬───────────────┘
                      │
          ┌───────────┴───────────┐
          │                       │
          ▼                       ▼
    Score ≤ 0.5             Score > 0.5
    ┌────────────┐         ┌────────────┐
    │   CLEAR    │         │   CLOUDY   │
    └──────┬─────┘         └──────┬─────┘
           │                      │
           ▼                      ▼
    ┌────────────┐         ┌────────────┐
    │ Queue for  │         │  Discard   │
    │ Downlink   │         │  (Save BW) │
    └────────────┘         └────────────┘
```

## Data Flow

```
┌─────────────────────────────────────────────────────┐
│                 38-Cloud Dataset                     │
│                                                      │
│  train_red/     train_green/    train_blue/         │
│  └─ image1.TIF  └─ image1.TIF   └─ image1.TIF      │
│  └─ image2.TIF  └─ image2.TIF   └─ image2.TIF      │
│                                                      │
│  train_gt/                                          │
│  └─ image1_fixedmask.TIF (ground truth)            │
│  └─ image2_fixedmask.TIF                           │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
          ┌────────────────────────┐
          │  Load & Stack RGB      │
          │  rgb = [R, G, B]       │
          └────────┬───────────────┘
                   │
                   ▼
          ┌────────────────────────┐
          │  Resize to 96×96       │
          │  Normalize ÷ 255       │
          └────────┬───────────────┘
                   │
                   ▼
          ┌────────────────────────┐
          │  Load Mask             │
          │  Count white pixels    │
          │  cloud% = white/total  │
          └────────┬───────────────┘
                   │
                   ▼
          ┌────────────────────────┐
          │  Create Label          │
          │  cloud% > 20% → 1      │
          │  cloud% ≤ 20% → 0      │
          └────────┬───────────────┘
                   │
                   ▼
          ┌────────────────────────┐
          │  X = images array      │
          │  y = labels array      │
          └────────┬───────────────┘
                   │
                   ▼
          ┌────────────────────────┐
          │  Split into:           │
          │  - X_train, y_train    │
          │  - X_val, y_val        │
          │  - X_test, y_test      │
          └────────────────────────┘
```

## Confusion Matrix Interpretation

```
                        PREDICTED
                 CLEAR  |  CLOUDY
              ─────────────────────
        CLEAR │   TN   |   FP    │
   TRUE       │  ✓✓✓   |   ✗✗    │  FP = Waste bandwidth!
              ─────────────────────
      CLOUDY  │   FN   |   TP    │
              │   ✗    |  ✓✓✓✓   │  FN = Miss data (less bad)
              ─────────────────────

TN (True Negative):  Correctly identified CLEAR → Send it ✓
TP (True Positive):  Correctly identified CLOUDY → Discard it ✓
FP (False Positive): Wrongly called CLEAR as CLOUDY → Miss data ✗
FN (False Negative): Wrongly called CLOUDY as CLEAR → Waste bandwidth ✗✗
```

## Metrics Formulas

```
                     TP + TN
Accuracy    = ─────────────────────
              TP + TN + FP + FN

                      TP
Precision   = ─────────────
              TP + FP
              (Of predicted CLOUDY, how many were truly cloudy?)

                      TP
Recall      = ─────────────
              TP + FN
              (Of actual CLOUDY, how many did we catch?)
```

## Model Size Breakdown

```
Layer                Output Shape       Parameters
──────────────────────────────────────────────────
Input               (96, 96, 3)        0
Conv2D-1            (94, 94, 32)       896
MaxPool2D-1         (47, 47, 32)       0
BatchNorm-1         (47, 47, 32)       128
Conv2D-2            (45, 45, 64)       18,496
MaxPool2D-2         (22, 22, 64)       0
BatchNorm-2         (22, 22, 64)       256
Conv2D-3            (20, 20, 64)       36,928
MaxPool2D-3         (10, 10, 64)       0
Flatten             (6400)             0
Dense-1             (64)               409,664
Dropout             (64)               0
Dense-2             (1)                65
──────────────────────────────────────────────────
Total Parameters:    ~466K
Model Size:          ~2-4 MB
```

## File Organization

```
Project Root/
│
├── Core Scripts
│   ├── train_model.py          # Full training pipeline
│   ├── quick_train.py          # Fast training (fewer samples)
│   ├── download_data.py        # Get 38-Cloud dataset
│   └── check_data.py           # Verify dataset structure
│
├── Utilities
│   ├── run_all.py              # Automated pipeline
│   └── generate_pdf_report.py  # Convert report to PDF
│
├── Documentation
│   ├── README.md               # Setup & overview
│   ├── USAGE_GUIDE.md          # Detailed instructions
│   ├── REPORT.md               # Results report (FILL THIS)
│   ├── PROJECT_SUMMARY.md      # Complete project overview
│   ├── ARCHITECTURE.md         # This file
│   └── SUBMISSION_CHECKLIST.md # Pre-submit checklist
│
├── Configuration
│   ├── requirements.txt        # Python dependencies
│   └── .gitignore             # Git ignore rules
│
└── Generated (after training)
    ├── model.h5                # Trained model
    ├── confusion_matrix.png    # CM visualization
    ├── misclassified_*.png     # Failure examples
    └── results.txt             # Metrics summary
```

## Key Design Decisions

### 1. Image Size: 96×96 or 128×128
- **Smaller** = Faster training, smaller model, faster inference
- **Larger** = Better detail, higher accuracy
- **Choice**: 96×96 for speed, adequate for cloud detection

### 2. Cloud Threshold: 20%
- Images with >20% cloud coverage → CLOUDY (1)
- Images with ≤20% cloud coverage → CLEAR (0)
- **Rationale**: Even partially cloudy images can be useful

### 3. Model Architecture: Lightweight CNN
- Only 3 conv blocks (not ResNet/VGG)
- **Rationale**: Must fit on satellite, fast inference
- Trade-off: Slightly lower accuracy for huge size/speed gains

### 4. Bands Used: RGB Only
- Not using NIR, SWIR, thermal bands
- **Rationale**: Simplicity, RGB sufficient for basic cloud detection
- **Trade-off**: NIR would improve accuracy but adds complexity

### 5. Training Data: 300-500 Samples
- Full dataset has thousands
- **Rationale**: Faster experimentation, avoid long downloads
- **Trade-off**: Lower accuracy, but acceptable for proof-of-concept

## Performance Targets

```
Metric              Target    Rationale
─────────────────────────────────────────────
Accuracy            >85%      Generally good performance
Precision           >80%      Minimize false positives
Recall              >75%      Can tolerate some misses
Model Size          <5 MB     Deployable to satellite
Inference Time      <50 ms    Real-time capable
Training Time       <20 min   Practical for iteration
```

## Use Case Flow

```
┌──────────────────────────────────────────────────────┐
│              SATELLITE OPERATION                      │
├──────────────────────────────────────────────────────┤
│                                                       │
│  ┌─────────────────────────────────────────┐        │
│  │ Satellite captures 100 images per day   │        │
│  └────────────────┬────────────────────────┘        │
│                   │                                  │
│                   ▼                                  │
│  ┌─────────────────────────────────────────┐        │
│  │ Run cloud classifier on each image      │        │
│  │ (~20ms per image = 2 seconds total)     │        │
│  └────────────────┬────────────────────────┘        │
│                   │                                  │
│       ┌───────────┴───────────┐                     │
│       ▼                       ▼                      │
│  ┌─────────┐            ┌─────────┐                │
│  │ 30 CLEAR│            │70 CLOUDY│                │
│  │ images  │            │ images  │                │
│  └────┬────┘            └────┬────┘                │
│       │                      │                      │
│       ▼                      ▼                      │
│  ┌─────────────┐       ┌──────────┐               │
│  │ Queue for   │       │ Discard  │               │
│  │ downlink    │       │ (save BW)│               │
│  └─────────────┘       └──────────┘               │
│       │                                             │
│       ▼                                             │
│  ┌─────────────────────────────────────────┐      │
│  │ Downlink 30 images instead of 100       │      │
│  │ 70% bandwidth savings!                  │      │
│  └─────────────────────────────────────────┘      │
│                                                     │
└─────────────────────────────────────────────────────┘
```

This architecture ensures:
- ✓ Small model size for satellite deployment
- ✓ Fast inference for real-time decisions
- ✓ Accurate enough to save significant bandwidth
- ✓ Simple enough to be reliable in space
- ✓ Easy to understand and maintain
