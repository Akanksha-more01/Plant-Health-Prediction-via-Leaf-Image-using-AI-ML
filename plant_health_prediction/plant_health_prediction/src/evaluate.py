"""
Plant Health Prediction - Model Evaluation & Visualisation
==========================================================
Run after training:  python src/evaluate.py
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, ConfusionMatrixDisplay
)
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator


MODEL_PATH     = "models/plant_health_model.keras"
CLASS_MAP_PATH = "models/class_names.json"
DATA_DIR       = "data/raw/PlantVillage"
IMAGE_SIZE     = (224, 224)
BATCH_SIZE     = 32


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────

def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_MAP_PATH) as f:
        class_map = {int(k): v for k, v in json.load(f).items()}
    return model, class_map


def build_test_generator(class_names):
    gen = ImageDataGenerator(rescale=1.0 / 255)
    return gen.flow_from_directory(
        DATA_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=class_names,
        shuffle=False,
    )


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def full_evaluation(model, test_gen, class_names, save_dir="models"):
    Path(save_dir).mkdir(exist_ok=True)

    print("[INFO] Running predictions …")
    y_prob = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_gen.classes

    # ── Classification report ──
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Save report as JSON
    with open(f"{save_dir}/eval_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # ── Per-class accuracy bar chart ──
    per_class_acc = {
        c: report[c]["recall"] for c in class_names if c in report
    }
    fig, ax = plt.subplots(figsize=(14, max(6, len(class_names) * 0.35)))
    names  = list(per_class_acc.keys())
    values = list(per_class_acc.values())
    colors = ["#2ecc71" if v >= 0.9 else "#f39c12" if v >= 0.7 else "#e74c3c" for v in values]
    ax.barh(names, values, color=colors)
    ax.set_xlabel("Recall")
    ax.set_title("Per-Class Recall — Plant Health Model")
    ax.axvline(0.9, color="gray", linestyle="--", alpha=0.6, label="90% threshold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/per_class_recall.png", dpi=150)
    plt.close()
    print(f"[INFO] Per-class recall chart → {save_dir}/per_class_recall.png")

    # ── Normalised confusion matrix ──
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(max(14, len(class_names)), max(12, len(class_names))))
    sns.heatmap(cm, annot=False, fmt=".2f", cmap="YlOrRd",
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                linewidths=0.3, linecolor="#111")
    ax.set_title("Normalised Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0,  fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/confusion_matrix_norm.png", dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix → {save_dir}/confusion_matrix_norm.png")

    # ── Overall stats ──
    acc     = np.mean(y_true == y_pred)
    top5    = np.mean([y_true[i] in np.argsort(y_prob[i])[::-1][:5] for i in range(len(y_true))])
    macro_f1 = report["macro avg"]["f1-score"]

    print(f"\n{'='*45}")
    print(f"  Overall Accuracy  : {acc*100:.2f}%")
    print(f"  Top-5 Accuracy    : {top5*100:.2f}%")
    print(f"  Macro F1-Score    : {macro_f1:.4f}")
    print(f"{'='*45}")

    return {"accuracy": acc, "top5_accuracy": top5, "macro_f1": macro_f1}


# ─────────────────────────────────────────────
# PREDICTION CONFIDENCE DISTRIBUTION
# ─────────────────────────────────────────────

def plot_confidence_distribution(model, test_gen, save_dir="models"):
    y_prob  = model.predict(test_gen, verbose=0)
    y_pred  = np.argmax(y_prob, axis=1)
    y_true  = test_gen.classes
    confs   = y_prob.max(axis=1)
    correct = (y_pred == y_true).astype(bool)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(confs[correct],  bins=40, alpha=0.7, color="#2ecc71", label="Correct")
    ax.hist(confs[~correct], bins=40, alpha=0.7, color="#e74c3c", label="Wrong")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Count")
    ax.set_title("Prediction Confidence Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/confidence_distribution.png", dpi=150)
    plt.close()
    print(f"[INFO] Confidence plot → {save_dir}/confidence_distribution.png")


if __name__ == "__main__":
    model, class_map = load_artifacts()
    class_names = [class_map[i] for i in range(len(class_map))]
    test_gen    = build_test_generator(class_names)

    full_evaluation(model, test_gen, class_names)
    plot_confidence_distribution(model, test_gen)
