"""
Plant Health Prediction - Inference Module
==========================================
Single-image and batch prediction utilities.
"""

import json
import numpy as np
from pathlib import Path
from PIL import Image
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
IMAGE_SIZE   = (224, 224)
MODEL_PATH   = "models/plant_health_model.keras"
CLASS_MAP_PATH = "models/class_names.json"

# Friendly disease descriptions (subset — extend as needed)
DISEASE_INFO = {
    "healthy": {
        "status"     : "Healthy 🌿",
        "severity"   : "None",
        "description": "The plant appears healthy with no visible disease symptoms.",
        "treatment"  : "Continue regular care: proper watering, sunlight, and fertilisation.",
        "color"      : "#2ecc71",
    },
    "default": {
        "status"     : "Disease Detected ⚠️",
        "severity"   : "Moderate",
        "description": "Symptoms of a foliar disease have been detected.",
        "treatment"  : "Consult an agronomist. Consider appropriate fungicide or pesticide.",
        "color"      : "#e74c3c",
    },
}

# ─────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────

_model      = None
_class_map  = None

def load_model_and_classes():
    global _model, _class_map
    if _model is None:
        _model = tf.keras.models.load_model(MODEL_PATH)
    if _class_map is None:
        with open(CLASS_MAP_PATH) as f:
            raw = json.load(f)
        _class_map = {int(k): v for k, v in raw.items()}
    return _model, _class_map


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────

def preprocess_image(img_input) -> np.ndarray:
    """
    Accept a filepath (str/Path) or PIL Image.
    Returns a (1, 224, 224, 3) float32 array normalised to [0, 1].
    """
    if isinstance(img_input, (str, Path)):
        img = Image.open(img_input).convert("RGB")
    elif isinstance(img_input, Image.Image):
        img = img_input.convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(img_input)}")

    img = img.resize(IMAGE_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# ─────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────

def predict(img_input, top_k: int = 5):
    """
    Predict plant health.

    Returns:
        dict with keys: predicted_class, confidence, top_k_predictions,
                        plant_name, disease_name, info
    """
    model, class_map = load_model_and_classes()
    arr   = preprocess_image(img_input)
    probs = model.predict(arr, verbose=0)[0]   # (num_classes,)

    top_indices = np.argsort(probs)[::-1][:top_k]
    top_preds   = [
        {"class": class_map[i], "confidence": float(probs[i])}
        for i in top_indices
    ]

    best_class = class_map[top_indices[0]]
    confidence = float(probs[top_indices[0]])

    # Parse "Plant___Disease" convention from PlantVillage
    parts = best_class.replace("___", "__").split("__")
    plant_name   = parts[0].replace("_", " ") if len(parts) > 0 else best_class
    disease_name = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"

    info_key = "healthy" if "healthy" in best_class.lower() else "default"
    info = DISEASE_INFO[info_key].copy()
    info["disease_name"] = disease_name

    return {
        "predicted_class"  : best_class,
        "confidence"       : confidence,
        "top_k_predictions": top_preds,
        "plant_name"       : plant_name,
        "disease_name"     : disease_name,
        "info"             : info,
    }


# ─────────────────────────────────────────────
# GRAD-CAM VISUALISATION
# ─────────────────────────────────────────────

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """Generate Grad-CAM heatmap for explainability."""
    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer(last_conv_layer_name).output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads       = tape.gradient(class_channel, conv_outputs)
    pooled      = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap     = conv_outputs @ pooled[..., tf.newaxis]
    heatmap     = tf.squeeze(heatmap)
    heatmap     = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(img_input, save_path: str = None):
    """
    Overlay Grad-CAM on the original image.
    Returns: (original PIL image, heatmap array, superimposed PIL image)
    """
    model, class_map = load_model_and_classes()
    img_array = preprocess_image(img_input)

    # Find last conv layer name
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer.name
            break
    # Fall back to base model's last conv if wrapped
    if last_conv is None:
        for layer in model.layers:
            if hasattr(layer, 'layers'):
                for sub in reversed(layer.layers):
                    if isinstance(sub, tf.keras.layers.Conv2D):
                        last_conv = layer.name  # use the wrapper layer name
                        break
            if last_conv:
                break

    heatmap = make_gradcam_heatmap(img_array, model, last_conv)

    # Resize heatmap to image size
    heatmap_resized = cv2.resize(heatmap, IMAGE_SIZE)
    heatmap_colored = cm.jet(heatmap_resized)[:, :, :3]
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)

    if isinstance(img_input, (str, Path)):
        orig = Image.open(img_input).convert("RGB").resize(IMAGE_SIZE)
    else:
        orig = img_input.convert("RGB").resize(IMAGE_SIZE)
    orig_arr = np.array(orig)

    superimposed = (orig_arr * 0.6 + heatmap_colored * 0.4).astype(np.uint8)
    superimposed_img = Image.fromarray(superimposed)

    if save_path:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(orig);             axes[0].set_title("Original");     axes[0].axis("off")
        axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
        axes[2].imshow(superimposed_img); axes[2].set_title("Overlay");     axes[2].axis("off")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    return orig, heatmap, superimposed_img


# ─────────────────────────────────────────────
# BATCH PREDICTION
# ─────────────────────────────────────────────

def predict_batch(image_paths: list, top_k: int = 3):
    """Predict health for a list of image paths."""
    results = []
    for p in image_paths:
        try:
            result = predict(p, top_k=top_k)
            result["filepath"] = str(p)
            results.append(result)
        except Exception as e:
            results.append({"filepath": str(p), "error": str(e)})
    return results


# ─────────────────────────────────────────────
# CLI DEMO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    img_path = sys.argv[1]
    result   = predict(img_path)

    print("\n" + "="*50)
    print("  PLANT HEALTH PREDICTION RESULT")
    print("="*50)
    print(f"  Plant       : {result['plant_name']}")
    print(f"  Condition   : {result['disease_name']}")
    print(f"  Confidence  : {result['confidence']*100:.1f}%")
    print(f"  Status      : {result['info']['status']}")
    print(f"  Treatment   : {result['info']['treatment']}")
    print("\n  Top Predictions:")
    for i, p in enumerate(result["top_k_predictions"], 1):
        print(f"    {i}. {p['class']:40s} {p['confidence']*100:5.1f}%")
    print("="*50)
