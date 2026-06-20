# Industrial Surface Crack Detection using CNN

An AI-Based Surface Crack Detection System using Convolutional Neural Networks (CNN) to identify cracks on industrial surfaces from image datasets. The system implements image preprocessing, data augmentation, feature extraction, and binary classification for accurate defect detection.

## Features
- Binary classification: Crack vs No Crack
- Automatic Train / Validation / Test split (70% / 15% / 15%)
- Image augmentation (rotation, zoom, flip, shift)
- 4-layer CNN with BatchNormalization and Dropout
- Training callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
- Accuracy and Loss graph generation
- Confusion Matrix and Classification Report
- Single image prediction function
- Best model auto-saved during training

## Tech Stack
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn

## Dataset Structure Required
```
CrackDataset/
├── Positive/    ← Images WITH cracks
└── Negative/    ← Images WITHOUT cracks
```

## Project Structure
```
surface-crack-detection-cnn/
├── crack_detection.py           # Main script — complete pipeline
├── CrackDataset/                # Input dataset folder
│   ├── Positive/                # Crack images
│   └── Negative/                # No crack images
├── Processed_CrackDataset/      # Auto-created after running
│   ├── train/
│   ├── validation/
│   └── test/
├── Best_Crack_Detection_Model.keras   # Auto-saved best model
├── Final_Crack_Detection_Model.keras  # Auto-saved final model
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

## Requirements
- Python 3.8 or higher

## Installation

**Step 1 — Clone the repository:**
```bash
git clone https://github.com/ShrutiGore31/surface-crack-detection-cnn.git
cd surface-crack-detection-cnn
```

**Step 2 — Install Python dependencies:**
```bash
pip install -r requirements.txt
```

**Step 3 — Add your dataset:**

Place your crack images inside the `CrackDataset` folder:
```
CrackDataset/Positive/   ← images with cracks
CrackDataset/Negative/   ← images without cracks
```

**Step 4 — Run the project:**
```bash
python crack_detection.py
```

## How It Works
```
Load CrackDataset (Positive / Negative folders)
        ↓
Validate Dataset Folders
        ↓
Split Images → Train (70%) / Validation (15%) / Test (15%)
        ↓
Apply Image Augmentation on Training Data
        ↓
Build 4-Layer CNN Model with BatchNorm + Dropout
        ↓
Train Model with EarlyStopping + ModelCheckpoint + ReduceLR
        ↓
Plot Accuracy and Loss Graphs
        ↓
Evaluate on Test Data
        ↓
Generate Confusion Matrix + Classification Report
        ↓
Save Final Model
        ↓
Single Image Prediction
```

## CNN Architecture
```
Input (128x128x3)
        ↓
Conv2D(32) → BatchNorm → MaxPooling
        ↓
Conv2D(64) → BatchNorm → MaxPooling
        ↓
Conv2D(128) → BatchNorm → MaxPooling
        ↓
Conv2D(256) → BatchNorm → MaxPooling
        ↓
Flatten
        ↓
Dense(256) → Dropout(0.5)
        ↓
Dense(128) → Dropout(0.3)
        ↓
Dense(1) → Sigmoid (Binary Output)
```

## Concepts Covered
- Convolutional Neural Networks (CNN)
- Binary Image Classification
- Image Preprocessing and Augmentation
- Batch Normalization
- Dropout Regularization
- EarlyStopping and ReduceLROnPlateau
- Confusion Matrix
- Classification Report (Precision, Recall, F1-Score)
- Model Checkpointing

## Future Improvements
- Add Grad-CAM visualization to highlight crack regions
- Deploy as a web app using Streamlit or Flask
- Support for multi-class crack severity detection
- Add real-time webcam crack detection

## License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Author
Shruti Vijay Gore
