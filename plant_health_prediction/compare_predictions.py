# compare_predictions.py
import tensorflow as tf
import cv2
import numpy as np
import pickle

# Load model and classes
model = tf.keras.models.load_model('plant_disease_model.h5')
with open('class_names.pkl', 'rb') as f:
    class_names = pickle.load(f)

def predict_method_1(image_path):
    """Method 1: Standard preprocessing"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return model.predict(img, verbose=0)[0]

def predict_method_2(image_path):
    """Method 2: Without normalization"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = np.expand_dims(img, axis=0)
    return model.predict(img, verbose=0)[0]

def predict_method_3(image_path):
    """Method 3: Different interpolation"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return model.predict(img, verbose=0)[0]

# Test all methods
image_path = input("Enter image path: ").strip().strip('"').strip("'")

print("\n" + "="*50)
print("TESTING DIFFERENT PREPROCESSING METHODS")
print("="*50)

methods = [
    ("Method 1 (Standard /255)", predict_method_1),
    ("Method 2 (No normalization)", predict_method_2),
    ("Method 3 (Cubic interpolation)", predict_method_3)
]

for method_name, method_func in methods:
    pred = method_func(image_path)
    top_idx = np.argmax(pred)
    top_conf = pred[top_idx] * 100
    print(f"\n{method_name}:")
    print(f"  → {class_names[top_idx]}: {top_conf:.2f}%")
    
    # Show top 3
    top_3 = np.argsort(pred)[-3:][::-1]
    print(f"  Top 3:")
    for idx in top_3:
        print(f"    - {class_names[idx]}: {pred[idx]*100:.2f}%")