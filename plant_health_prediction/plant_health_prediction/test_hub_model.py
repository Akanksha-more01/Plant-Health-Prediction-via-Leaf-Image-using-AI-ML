import tensorflow as tf
import tensorflow_hub as hub
import cv2
import numpy as np
import json
import os

print("="*60)
print("🌿 USING GOOGLE'S PRE-TRAINED MODEL")
print("="*60)

# Load pre-trained model
print("\n📥 Loading model from TensorFlow Hub...")
model_url = "https://tfhub.dev/google/plant_disease/1"

try:
    model = hub.load(model_url)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("\nTrying alternative model...")
    model_url = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
    model = hub.load(model_url)
    print("✅ Alternative model loaded")

# PlantVillage class names (38 classes)
class_names = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry___healthy', 'Cherry___Powdery_mildew',
    'Corn___Cercospora_leaf_spot', 'Corn___Common_rust', 'Corn___healthy',
    'Corn___Northern_Leaf_Blight', 'Grape___Black_rot', 'Grape___Esca',
    'Grape___healthy', 'Grape___Leaf_blight', 'Orange___Haunglongbing',
    'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper___Bacterial_spot',
    'Pepper___healthy', 'Potato___Early_blight', 'Potato___healthy',
    'Potato___Late_blight', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___healthy', 'Strawberry___Leaf_scorch',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___healthy',
    'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites', 'Tomato___Target_Spot', 'Tomato___Tomato_mosaic_virus',
    'Tomato___Yellow_Leaf_Curl_Virus'
]

def predict_disease(image_path):
    """Predict plant disease from image"""
    # Load and preprocess
    img = cv2.imread(image_path)
    if img is None:
        return None, 0
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    
    # Predict
    predictions = model(img)
    
    # Handle different output formats
    if hasattr(predictions, 'numpy'):
        predictions = predictions.numpy()
    
    if len(predictions.shape) > 1:
        predictions = predictions[0]
    
    # Get top predictions
    top_5 = np.argsort(predictions)[-5:][::-1]
    
    print("\n" + "="*60)
    print("🌿 PREDICTION RESULTS")
    print("="*60)
    
    for i, idx in enumerate(top_5):
        confidence = predictions[idx] * 100
        print(f"{i+1}. {class_names[idx]}: {confidence:.2f}%")
    
    best_idx = top_5[0]
    best_disease = class_names[best_idx]
    best_confidence = predictions[best_idx] * 100
    
    print("\n" + "="*60)
    print(f"🎯 DIAGNOSIS: {best_disease}")
    print(f"📊 CONFIDENCE: {best_confidence:.2f}%")
    
    if 'healthy' in best_disease.lower():
        print("✅ STATUS: Healthy plant")
    else:
        print("⚠️ STATUS: Diseased - Treatment recommended")
    print("="*60)
    
    return best_disease, best_confidence

# Test with an image
print("\n" + "="*60)
image_path = input("📸 Enter image path: ").strip().strip('"').strip("'")

if os.path.exists(image_path):
    predict_disease(image_path)
else:
    print(f"❌ File not found: {image_path}")
    print("\n💡 Tip: Use one of these test images:")
    if os.path.exists('test_images'):
        for f in os.listdir('test_images'):
            print(f"   test_images/{f}")