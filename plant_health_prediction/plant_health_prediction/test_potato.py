import tensorflow as tf
import numpy as np
import cv2
import json
import os

# Load model
model = tf.keras.models.load_model('models/plant_health_model.keras')
with open('models/class_names.json', 'r') as f:
    class_names = json.load(f)

# Get image path
image_path = input("Drag and drop your potato image here: ").strip().strip('"')

if os.path.exists(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    
    predictions = model.predict(img, verbose=0)[0]
    
    # Get top 5 predictions
    top_5_idx = np.argsort(predictions)[-5:][::-1]
    
    print("\n" + "=" * 50)
    print("TOP 5 PREDICTIONS:")
    print("=" * 50)
    for i, idx in enumerate(top_5_idx):
        print(f"{i+1}. {class_names[idx]}: {predictions[idx]:.2%}")
    
    # Check all potato-related predictions
    print("\n" + "=" * 50)
    print("ALL POTATO PREDICTIONS:")
    print("=" * 50)
    potato_classes = [(i, name, predictions[i]) for i, name in enumerate(class_names) if 'Potato' in name]
    for idx, name, conf in sorted(potato_classes, key=lambda x: x[2], reverse=True):
        print(f"{name}: {conf:.2%}")