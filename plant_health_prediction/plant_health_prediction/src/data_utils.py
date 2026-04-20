"""
Plant Health Prediction - Data Preprocessing Utilities
=======================================================
Download & prepare the PlantVillage dataset for training.
"""

import os
import shutil
import zipfile
import urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
import json


# ─────────────────────────────────────────────
# PLANTVILLAGE DISEASE CLASSES (38 classes)
# ─────────────────────────────────────────────
PLANT_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
    "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites_Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]


# ─────────────────────────────────────────────
# DATASET VALIDATION
# ─────────────────────────────────────────────

def validate_dataset(data_dir: str) -> dict:
    """
    Validate dataset structure and return statistics.
    Expects: data_dir/<ClassName>/<image.jpg>
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    stats = {}
    total = 0
    for class_dir in sorted(data_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        count = len(list(class_dir.glob("*.[jJpP][pPnN][gG]*")))
        stats[class_dir.name] = count
        total += count

    print(f"[VALIDATE] Classes: {len(stats)}")
    print(f"[VALIDATE] Total images: {total}")
    print(f"[VALIDATE] Min per class: {min(stats.values())}")
    print(f"[VALIDATE] Max per class: {max(stats.values())}")
    return {"classes": stats, "total": total}


# ─────────────────────────────────────────────
# IMAGE QUALITY FILTER
# ─────────────────────────────────────────────

def filter_corrupt_images(data_dir: str) -> int:
    """Remove unreadable or zero-size image files. Returns count removed."""
    removed = 0
    for img_path in Path(data_dir).rglob("*.[jJpP][pPnN][gG]*"):
        if img_path.stat().st_size == 0:
            img_path.unlink()
            removed += 1
            continue
        try:
            with Image.open(img_path) as img:
                img.verify()
        except Exception:
            img_path.unlink()
            removed += 1
    print(f"[FILTER] Removed {removed} corrupt/empty images.")
    return removed


# ─────────────────────────────────────────────
# RESIZE & NORMALISE
# ─────────────────────────────────────────────

def resize_dataset(src_dir: str, dst_dir: str, size: tuple = (224, 224)):
    """
    Copy and resize all images from src_dir → dst_dir.
    Preserves class subfolder structure.
    """
    src, dst = Path(src_dir), Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    all_images = list(src.rglob("*.[jJpP][pPnN][gG]*"))

    print(f"[RESIZE] Processing {len(all_images)} images …")
    for img_path in tqdm(all_images, desc="Resizing"):
        relative = img_path.relative_to(src)
        out_path = dst / relative
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB").resize(size, Image.LANCZOS)
                img.save(out_path, "JPEG", quality=90)
        except Exception as e:
            print(f"[WARN] Skipping {img_path.name}: {e}")
    print(f"[RESIZE] Done. Output → {dst}")


# ─────────────────────────────────────────────
# CLASS WEIGHT COMPUTATION (for imbalanced data)
# ─────────────────────────────────────────────

def compute_class_weights(data_dir: str) -> dict:
    """Compute inverse-frequency class weights for imbalanced datasets."""
    stats = validate_dataset(data_dir)["classes"]
    class_names = sorted(stats.keys())
    counts = np.array([stats[c] for c in class_names], dtype=np.float32)
    total = counts.sum()
    weights = total / (len(class_names) * counts)

    result = {i: float(w) for i, w in enumerate(weights)}
    print("[CLASS WEIGHTS]")
    for i, name in enumerate(class_names):
        print(f"  {name:50s} → {result[i]:.3f}")
    return result


# ─────────────────────────────────────────────
# MOCK DATA GENERATOR (for testing without dataset)
# ─────────────────────────────────────────────

def generate_mock_dataset(out_dir: str, n_per_class: int = 10):
    """
    Generate a tiny synthetic dataset for smoke-testing the pipeline.
    Each class gets `n_per_class` random 224×224 JPEG images.
    """
    out = Path(out_dir)
    print(f"[MOCK] Generating mock dataset in {out} …")
    for cls in PLANT_CLASSES[:5]:           # 5 classes for brevity
        cls_dir = out / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
            img.save(cls_dir / f"mock_{i:04d}.jpg")
    print(f"[MOCK] Done — {5 * n_per_class} images created.")


# ─────────────────────────────────────────────
# DATASET DOWNLOAD INSTRUCTIONS
# ─────────────────────────────────────────────

DOWNLOAD_INSTRUCTIONS = """
╔══════════════════════════════════════════════════════════════════╗
║            PLANTVILLAGE DATASET — DOWNLOAD GUIDE                ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Option 1 — Kaggle CLI (recommended)                            ║
║  ─────────────────────────────────────                          ║
║  pip install kaggle                                             ║
║  kaggle datasets download -d emmarex/plantdisease              ║
║  unzip plantdisease.zip -d data/raw/                            ║
║                                                                  ║
║  Option 2 — Kaggle web                                          ║
║  ────────────────────                                           ║
║  https://www.kaggle.com/datasets/emmarex/plantdisease           ║
║  Download → extract to data/raw/PlantVillage/                   ║
║                                                                  ║
║  Option 3 — TensorFlow Datasets                                 ║
║  ─────────────────────────────                                  ║
║  pip install tensorflow-datasets                                ║
║  import tensorflow_datasets as tfds                             ║
║  ds = tfds.load('plant_village', split='train')                 ║
║                                                                  ║
║  Expected folder structure after extraction:                    ║
║  data/raw/PlantVillage/                                         ║
║    ├── Apple___Apple_scab/  (*.jpg)                             ║
║    ├── Apple___healthy/     (*.jpg)                             ║
║    └── ...                  (38 classes total)                  ║
╚══════════════════════════════════════════════════════════════════╝
"""


if __name__ == "__main__":
    print(DOWNLOAD_INSTRUCTIONS)
    generate_mock_dataset("data/raw/PlantVillage_mock", n_per_class=5)
