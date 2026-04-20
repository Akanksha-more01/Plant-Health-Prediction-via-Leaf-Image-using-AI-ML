import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os

# Load model
model_path = 'models/plant_health_model.keras'
print(f"Loading model from {model_path}...")

if not os.path.exists(model_path):
    print(f"❌ Model not found at {model_path}")
    print("Please check the path or copy your model to:", os.path.abspath(model_path))
    exit()

model = load_model(model_path)
print("✅ Model loaded successfully!")

# Get model info
print(f"\n📊 Model Information:")
print(f"Input shape: {model.input_shape}")
print(f"Output shape: {model.output_shape}")

# Try to get number of classes
num_classes = model.output_shape[-1]
print(f"Number of classes: {num_classes}")

# Test with a dummy image
dummy_img = np.random.rand(1, 224, 224, 3).astype('float32')
try:
    prediction = model.predict(dummy_img)
    print(f"✅ Model inference successful!")
    print(f"Prediction shape: {prediction.shape}")
except Exception as e:
    print(f"❌ Inference failed: {e}")

print("\n🎯 Your model is ready for the web app!")