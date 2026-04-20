# debug_model.py
import tensorflow as tf
import pickle
import numpy as np

# Load model
model = tf.keras.models.load_model('plant_disease_model.h5')
print(f"✅ Model loaded")
print(f"📊 Model input shape: {model.input_shape}")
print(f"📊 Model output shape: {model.output_shape}")

# Load class names
with open('class_names.pkl', 'rb') as f:
    class_names = pickle.load(f)
print(f"📋 Number of classes: {len(class_names)}")
print(f"📋 First 5 classes: {class_names[:5]}")

# Test with random input
random_input = np.random.random((1, 224, 224, 3))
predictions = model.predict(random_input, verbose=0)
print(f"\n✅ Model works! Prediction shape: {predictions.shape}")
print(f"✅ Sum of probabilities: {np.sum(predictions[0]):.4f} (should be ~1.0)")