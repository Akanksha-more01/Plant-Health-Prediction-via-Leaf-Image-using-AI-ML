"""
Plant Health Prediction - Model Training Script
================================================
Uses Transfer Learning with EfficientNetB3 on PlantVillage Dataset
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CONFIG = {
    "data_dir"      : "data/raw/PlantVillage",   # path to PlantVillage dataset
    "model_dir"     : "models",
    "image_size"    : (224, 224),
    "batch_size"    : 32,
    "epochs"        : 50,
    "learning_rate" : 1e-4,
    "dropout_rate"  : 0.4,
    "seed"          : 42,
    "val_split"     : 0.15,
    "test_split"    : 0.15,
}

# ─────────────────────────────────────────────
# DATASET UTILITIES
# ─────────────────────────────────────────────

def get_class_names(data_dir: str):
    """Return sorted list of class folder names."""
    p = Path(data_dir)
    return sorted([d.name for d in p.iterdir() if d.is_dir()])


def build_dataframe(data_dir: str):
    """Walk dataset folder and build a DataFrame of (filepath, label)."""
    records = []
    for label in get_class_names(data_dir):
        folder = Path(data_dir) / label
        for img_path in folder.glob("*.[jJpP][pPnN][gG]*"):
            records.append({"filepath": str(img_path), "label": label})
    df = pd.DataFrame(records).sample(frac=1, random_state=CONFIG["seed"]).reset_index(drop=True)
    print(f"[INFO] Total images found: {len(df)}")
    print(f"[INFO] Number of classes : {df['label'].nunique()}")
    return df


# ─────────────────────────────────────────────
# DATA GENERATORS
# ─────────────────────────────────────────────

def create_generators(df, class_names):
    """Split df and return train / val / test generators."""
    df_train, df_temp = train_test_split(
        df, test_size=CONFIG["val_split"] + CONFIG["test_split"],
        stratify=df["label"], random_state=CONFIG["seed"]
    )
    df_val, df_test = train_test_split(
        df_temp, test_size=0.5,
        stratify=df_temp["label"], random_state=CONFIG["seed"]
    )

    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode="nearest",
    )
    valid_aug = ImageDataGenerator(rescale=1.0 / 255)

    def make_gen(aug, df_split, shuffle):
        return aug.flow_from_dataframe(
            df_split,
            x_col="filepath",
            y_col="label",
            target_size=CONFIG["image_size"],
            batch_size=CONFIG["batch_size"],
            class_mode="categorical",
            classes=class_names,
            shuffle=shuffle,
        )

    return (
        make_gen(train_aug, df_train, shuffle=True),
        make_gen(valid_aug, df_val,   shuffle=False),
        make_gen(valid_aug, df_test,  shuffle=False),
        df_test,
    )


# ─────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────

def build_model(num_classes: int):
    """
    Transfer-learning model:
      EfficientNetB3 (ImageNet weights, frozen) → GlobalAveragePooling
      → BatchNorm → Dense(512, swish) → Dropout → Dense(num_classes, softmax)
    """
    base = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=(*CONFIG["image_size"], 3),
    )
    base.trainable = False  # freeze backbone initially

    inputs = keras.Input(shape=(*CONFIG["image_size"], 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="swish")(x)
    x = layers.Dropout(CONFIG["dropout_rate"])(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="PlantHealthNet")

    model.compile(
        optimizer=keras.optimizers.Adam(CONFIG["learning_rate"]),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )
    return model, base


def unfreeze_top_layers(model, base_model, num_layers: int = 30):
    """Fine-tune the top `num_layers` of the backbone."""
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False
    model.compile(
        optimizer=keras.optimizers.Adam(CONFIG["learning_rate"] / 10),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )
    print(f"[INFO] Fine-tuning top {num_layers} backbone layers.")


# ─────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────

def get_callbacks(stage: str):
    os.makedirs(CONFIG["model_dir"], exist_ok=True)
    return [
        ModelCheckpoint(
            filepath=f"{CONFIG['model_dir']}/best_{stage}.keras",
            monitor="val_accuracy", save_best_only=True, verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy", patience=8,
            restore_best_weights=True, verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4,
            min_lr=1e-7, verbose=1,
        ),
        TensorBoard(log_dir=f"logs/{stage}"),
    ]


# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────

def evaluate(model, test_gen, class_names):
    print("\n[INFO] Evaluating on test set …")
    loss, acc, top3 = model.evaluate(test_gen, verbose=0)
    print(f"  Test Loss     : {loss:.4f}")
    print(f"  Test Accuracy : {acc*100:.2f}%")
    print(f"  Top-3 Acc     : {top3*100:.2f}%")

    y_pred = np.argmax(model.predict(test_gen, verbose=0), axis=1)
    y_true = test_gen.classes

    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\nClassification Report:\n", report)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(18, 16))
    sns.heatmap(cm, annot=False, fmt="d", cmap="YlOrRd",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix – Plant Health Prediction")
    plt.tight_layout()
    plt.savefig(f"{CONFIG['model_dir']}/confusion_matrix.png", dpi=150)
    plt.close()
    print("[INFO] Confusion matrix saved.")


def plot_history(h1, h2=None):
    metric_sets = [("accuracy", "val_accuracy"), ("loss", "val_loss")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs1 = range(1, len(h1.history["accuracy"]) + 1)

    for ax, (train_key, val_key) in zip(axes, metric_sets):
        ax.plot(epochs1, h1.history[train_key], label="Train (Phase 1)")
        ax.plot(epochs1, h1.history[val_key],   label="Val   (Phase 1)")
        if h2:
            epochs2 = range(len(epochs1) + 1, len(epochs1) + len(h2.history[train_key]) + 1)
            ax.plot(epochs2, h2.history[train_key], "--", label="Train (Phase 2)")
            ax.plot(epochs2, h2.history[val_key],   "--", label="Val   (Phase 2)")
        ax.set_title(train_key.capitalize())
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{CONFIG['model_dir']}/training_history.png", dpi=150)
    plt.close()
    print("[INFO] Training history plot saved.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    tf.random.set_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    # 1. Load data
    df = build_dataframe(CONFIG["data_dir"])
    class_names = get_class_names(CONFIG["data_dir"])
    num_classes  = len(class_names)

    # Save class index map
    class_map = {i: name for i, name in enumerate(class_names)}
    with open(f"{CONFIG['model_dir']}/class_names.json", "w") as f:
        json.dump(class_map, f, indent=2)
    print(f"[INFO] Class names saved → {CONFIG['model_dir']}/class_names.json")

    # 2. Generators
    train_gen, val_gen, test_gen, df_test = create_generators(df, class_names)

    # 3. Build model
    model, base_model = build_model(num_classes)
    model.summary()

    # Phase 1 – train head only
    print("\n[PHASE 1] Training classification head …")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=CONFIG["epochs"],
        callbacks=get_callbacks("phase1"),
        verbose=1,
    )

    # Phase 2 – fine-tune backbone
    print("\n[PHASE 2] Fine-tuning …")
    unfreeze_top_layers(model, base_model, num_layers=30)
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=CONFIG["epochs"] // 2,
        callbacks=get_callbacks("phase2"),
        verbose=1,
    )

    # 4. Evaluate
    evaluate(model, test_gen, class_names)
    plot_history(history1, history2)

    # 5. Save final model
    model.save(f"{CONFIG['model_dir']}/plant_health_model.keras")
    print(f"\n[INFO] Model saved → {CONFIG['model_dir']}/plant_health_model.keras")


if __name__ == "__main__":
    main()
