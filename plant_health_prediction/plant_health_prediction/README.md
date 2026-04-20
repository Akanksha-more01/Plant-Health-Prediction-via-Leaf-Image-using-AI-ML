# 🌿 Plant Health Prediction with AI/ML

Detect plant diseases from leaf photographs using deep learning (Transfer Learning with EfficientNetB3).

---

## 📋 Project Overview

| Property       | Detail                                      |
|----------------|---------------------------------------------|
| **Model**      | EfficientNetB3 (Transfer Learning)          |
| **Dataset**    | PlantVillage (54,306 images, 38 classes)    |
| **Framework**  | TensorFlow / Keras                          |
| **Interface**  | Flask Web App + REST API                    |
| **Explainability** | Grad-CAM visualisation                  |
| **Accuracy**   | ~96–98% (top-1 on PlantVillage test set)    |

---

## 🗂️ Project Structure

```
plant_health_prediction/
│
├── app.py                      # Flask web application
├── requirements.txt            # Python dependencies
│
├── src/
│   ├── train.py                # Model training (Phase 1 + Phase 2 fine-tuning)
│   ├── predict.py              # Inference + Grad-CAM explainability
│   ├── evaluate.py             # Evaluation metrics & visualisations
│   └── data_utils.py           # Dataset utilities & preprocessing
│
├── notebooks/
│   └── EDA_and_Exploration.ipynb   # Exploratory Data Analysis
│
├── models/                     # Saved models & artefacts (created after training)
│   ├── plant_health_model.keras
│   ├── class_names.json
│   ├── training_history.png
│   └── confusion_matrix.png
│
├── data/
│   ├── raw/PlantVillage/       # Place dataset here
│   └── processed/              # Resized images (optional)
│
├── templates/
│   └── index.html              # Web UI
│
└── static/
    └── uploads/                # Uploaded & Grad-CAM images
```

---

## 🚀 Quick Start

### Step 1 — Install Dependencies

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Download Dataset

Download the **PlantVillage** dataset from Kaggle:

```bash
pip install kaggle
kaggle datasets download -d emmarex/plantdisease
unzip plantdisease.zip -d data/raw/
```

Or visit: https://www.kaggle.com/datasets/emmarex/plantdisease

Expected structure:
```
data/raw/PlantVillage/
    Apple___Apple_scab/      ← contains *.jpg images
    Apple___healthy/
    Tomato___Late_blight/
    ...  (38 class folders)
```

### Step 3 — Train the Model

```bash
python src/train.py
```

Training runs in two phases:
- **Phase 1**: Train classification head (backbone frozen, ~20 epochs)
- **Phase 2**: Fine-tune top 30 backbone layers (~25 epochs)

Outputs saved to `models/`:
- `plant_health_model.keras`
- `class_names.json`
- `training_history.png`
- `confusion_matrix.png`

### Step 4 — Run the Web App

```bash
python app.py
```

Open: http://localhost:5000

Upload any leaf photo → get disease prediction + Grad-CAM explanation.

### Step 5 — CLI Prediction

```bash
python src/predict.py path/to/leaf.jpg
```

---

## 🧠 Model Architecture

```
Input (224×224×3)
       ↓
EfficientNetB3 backbone (ImageNet weights)
  → Phase 1: Frozen | Phase 2: Top 30 layers unfrozen
       ↓
GlobalAveragePooling2D
       ↓
BatchNormalization
       ↓
Dense(512, activation='swish')
       ↓
Dropout(0.4)
       ↓
Dense(38, activation='softmax')
       ↓
Predicted Class + Confidence
```

---

## 🔬 Supported Plant Diseases (38 Classes)

| Plant       | Diseases Detected                                              |
|-------------|----------------------------------------------------------------|
| Apple       | Scab, Black Rot, Cedar Rust, Healthy                          |
| Tomato      | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Mosaic Virus, etc. |
| Corn        | Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy    |
| Grape       | Black Rot, Esca, Leaf Blight, Healthy                         |
| Potato      | Early Blight, Late Blight, Healthy                            |
| Pepper      | Bacterial Spot, Healthy                                        |
| Peach       | Bacterial Spot, Healthy                                        |
| ...and more |                                                                |

---

## 📊 Evaluation

```bash
python src/evaluate.py
```

Generates:
- `per_class_recall.png` — bar chart per disease class
- `confusion_matrix_norm.png` — normalised confusion matrix
- `confidence_distribution.png` — correct vs wrong prediction confidence
- `eval_report.json` — full precision / recall / F1 per class

---

## 🔍 Grad-CAM Explainability

The web app automatically generates **Grad-CAM** (Gradient-weighted Class Activation Mapping) overlays, showing which leaf regions most influenced the prediction. This helps agronomists trust and verify model decisions.

---

## ⚙️ Configuration

Edit `CONFIG` dict in `src/train.py`:

```python
CONFIG = {
    "data_dir"      : "data/raw/PlantVillage",
    "image_size"    : (224, 224),
    "batch_size"    : 32,
    "epochs"        : 50,
    "learning_rate" : 1e-4,
    "dropout_rate"  : 0.4,
    ...
}
```

---

## 📦 API Endpoint

```
POST /predict
Content-Type: multipart/form-data
Body: file=<image>

Response (JSON):
{
  "predicted_class": "Tomato___Late_blight",
  "confidence": 0.972,
  "plant_name": "Tomato",
  "disease_name": "Late blight",
  "top_k_predictions": [...],
  "info": {
    "status": "Disease Detected ⚠️",
    "severity": "Moderate",
    "treatment": "..."
  },
  "image_url": "/static/uploads/...",
  "gradcam_url": "/static/uploads/..."
}
```

---

## 📚 References

- [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)
- [EfficientNet Paper](https://arxiv.org/abs/1905.11946)
- [Grad-CAM Paper](https://arxiv.org/abs/1610.02391)
- [TensorFlow Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)

---

## 📄 License

MIT License — free for academic and commercial use.
