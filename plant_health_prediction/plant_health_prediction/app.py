from flask import Flask, render_template, request, jsonify, send_from_directory, session, redirect, url_for
from flask_cors import CORS
from functools import wraps
import os
import uuid
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
import json

app = Flask(__name__)
CORS(app)
app.secret_key = 'plant_health_secret_key_8899' # In production, use an environment variable

# Configuration
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max

# Model paths
MODEL_PATH_KERAS = '../models/plant_health_model.keras'
MODEL_PATH_TFLITE = '../models/plant_health_model.tflite'

# Fallback paths
if not os.path.exists(MODEL_PATH_KERAS):
    MODEL_PATH_KERAS = 'models/plant_health_model.keras'
if not os.path.exists(MODEL_PATH_TFLITE):
    MODEL_PATH_TFLITE = 'models/plant_health_model.tflite'

# Initialize models
model_keras = None
interpreter = None
model_type = None

# Prefer TFLite for performance
if os.path.exists(MODEL_PATH_TFLITE):
    try:
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH_TFLITE)
        interpreter.allocate_tensors()
        model_type = "TFLite"
        print("✅ TFLite Model loaded successfully! (Optimized for speed)")
    except Exception as e:
        print(f"⚠️ Error loading TFLite model: {e}")

# Fallback to Keras
if model_type is None and os.path.exists(MODEL_PATH_KERAS):
    try:
        model_keras = load_model(MODEL_PATH_KERAS)
        model_type = "Keras"
        print("✅ Keras Model loaded successfully! (Standard format)")
    except Exception as e:
        print(f"⚠️ Error loading Keras model: {e}")

if model_type is None:
    print("❌ No model found at any expected path")


# Load class names
CLASS_PATH = '../models/class_names.json'
if not os.path.exists(CLASS_PATH):
    CLASS_PATH = 'models/class_names.json'

if os.path.exists(CLASS_PATH):
    with open(CLASS_PATH, 'r') as f:
        CLASSES = json.load(f)
    print(f"✅ Loaded {len(CLASSES)} disease classes")
else:
    print("❌ Class names not found")
    CLASSES = []

def get_plant_type(class_name):
    """Extract and format plant type from class name"""
    if '___' in class_name:
        plant = class_name.split('___')[0]
        plant = plant.replace('_', ' ').title()
        # Special cases
        plant = plant.replace('Pepper, Bell', 'Bell Pepper')
        plant = plant.replace('Corn Maize', 'Corn')
        plant = plant.replace('Cherry Including Sour', 'Cherry')
        return plant
    return class_name.replace('_', ' ').title()

def get_disease_name(class_name):
    """Extract and format disease name from class name"""
    if '___' in class_name:
        disease_part = class_name.split('___')[1]
        disease = disease_part.replace('_', ' ')
        
        # Grape diseases
        if 'grape' in class_name.lower():
            if 'black rot' in disease.lower():
                return 'Black Rot'
            elif 'esca' in disease.lower():
                return 'Esca (Black Measles)'
            elif 'leaf blight' in disease.lower():
                return 'Leaf Blight'
            elif 'healthy' in disease.lower():
                return 'Healthy'
        
        # Potato diseases
        elif 'potato' in class_name.lower():
            if 'early blight' in disease.lower():
                return 'Early Blight'
            elif 'late blight' in disease.lower():
                return 'Late Blight'
            elif 'healthy' in disease.lower():
                return 'Healthy'
        
        # Tomato diseases
        elif 'tomato' in class_name.lower():
            if 'yellow leaf curl virus' in disease.lower():
                return 'Yellow Leaf Curl Virus'
            elif 'tomato mosaic virus' in disease.lower():
                return 'Tomato Mosaic Virus'
            elif 'target spot' in disease.lower():
                return 'Target Spot'
            elif 'leaf mold' in disease.lower():
                return 'Leaf Mold'
            elif 'spider mites' in disease.lower():
                return 'Spider Mites'
            elif 'early blight' in disease.lower():
                return 'Early Blight'
            elif 'late blight' in disease.lower():
                return 'Late Blight'
            elif 'bacterial spot' in disease.lower():
                return 'Bacterial Spot'
            elif 'septoria leaf spot' in disease.lower():
                return 'Septoria Leaf Spot'
            elif 'healthy' in disease.lower():
                return 'Healthy'
        
        # Apple diseases
        elif 'apple' in class_name.lower():
            if 'cedar apple rust' in disease.lower():
                return 'Cedar Apple Rust'
            elif 'black rot' in disease.lower():
                return 'Black Rot'
            elif 'apple scab' in disease.lower():
                return 'Apple Scab'
            elif 'healthy' in disease.lower():
                return 'Healthy'
        
        # Corn diseases
        elif 'corn' in class_name.lower():
            if 'cercospora leaf spot' in disease.lower():
                return 'Cercospora Leaf Spot'
            elif 'common rust' in disease.lower():
                return 'Common Rust'
            elif 'northern leaf blight' in disease.lower():
                return 'Northern Leaf Blight'
            elif 'healthy' in disease.lower():
                return 'Healthy'
        
        # Pepper diseases
        elif 'pepper' in class_name.lower():
            if 'bacterial spot' in disease.lower():
                return 'Bacterial Spot'
            elif 'healthy' in disease.lower():
                return 'Healthy'
        
        # Cherry diseases
        elif 'cherry' in class_name.lower():
            if 'powdery mildew' in disease.lower():
                return 'Powdery Mildew'
            elif 'healthy' in disease.lower():
                return 'Healthy'
        
        # Strawberry diseases
        elif 'strawberry' in class_name.lower():
            if 'leaf scorch' in disease.lower():
                return 'Leaf Scorch'
            elif 'healthy' in disease.lower():
                return 'Healthy'
        
        # Peach diseases
        elif 'peach' in class_name.lower():
            if 'bacterial spot' in disease.lower():
                return 'Bacterial Spot'
            elif 'healthy' in disease.lower():
                return 'Healthy'
        
        # Orange diseases
        elif 'orange' in class_name.lower():
            if 'haunglongbing' in disease.lower():
                return 'Citrus Greening'
        
        # Squash diseases
        elif 'squash' in class_name.lower():
            if 'powdery mildew' in disease.lower():
                return 'Powdery Mildew'
        
        # Blueberry, Raspberry, Soybean
        elif any(x in class_name.lower() for x in ['blueberry', 'raspberry', 'soybean']):
            if 'healthy' in disease.lower():
                return 'Healthy'
        
        # Default
        else:
            if 'healthy' in disease.lower():
                return 'Healthy'
            elif 'powdery mildew' in disease.lower():
                return 'Powdery Mildew'
            elif 'leaf scorch' in disease.lower():
                return 'Leaf Scorch'
            elif 'bacterial spot' in disease.lower():
                return 'Bacterial Spot'
            else:
                return disease.title()
    return class_name.replace('_', ' ').title()

def get_treatment(class_name):
    """Get treatment recommendation based on disease"""
    class_lower = class_name.lower()
    
    if 'healthy' in class_lower:
        return "✅ Continue regular care. Ensure proper watering (2-3 times per week), adequate sunlight (6-8 hours), and balanced fertilizer monthly."
    elif 'scab' in class_lower:
        return "🍄 Apply fungicide containing myclobutanil or captan every 7-10 days. Remove and destroy fallen leaves."
    elif 'black rot' in class_lower and 'grape' in class_lower:
        return "🍄 Apply fungicide. Remove infected berries and canes. Improve air circulation through pruning."
    elif 'black rot' in class_lower:
        return "⚠️ Remove affected plant parts. Apply fungicide. Improve soil drainage."
    elif 'rust' in class_lower:
        return "🍄 Apply fungicide (neem oil or sulfur-based). Remove infected leaves. Ensure good air circulation."
    elif 'mildew' in class_lower:
        return "🌿 Apply neem oil or potassium bicarbonate. Reduce humidity. Water at base of plant."
    elif 'blight' in class_lower:
        return "⚠️ Remove infected plants. Apply copper-based fungicide. Practice crop rotation."
    elif 'esca' in class_lower:
        return "🍄 Remove infected vines. Apply fungicide. Improve vineyard sanitation."
    elif 'leaf blight' in class_lower:
        return "🍄 Apply fungicide. Remove affected leaves. Ensure good air circulation."
    elif 'bacterial spot' in class_lower:
        return "🦠 Apply copper-based bactericide. Remove infected leaves. Avoid overhead watering."
    elif 'spot' in class_lower:
        return "🍄 Apply fungicide. Remove affected leaves. Avoid overhead watering."
    elif 'mosaic' in class_lower or 'virus' in class_lower or 'curl' in class_lower:
        return "🦠 Remove infected plants. Control vector insects. Use disease-resistant varieties."
    elif 'mites' in class_lower:
        return "🐛 Apply insecticidal soap or neem oil every 3-5 days. Increase humidity."
    elif 'mold' in class_lower:
        return "🍄 Apply fungicide. Improve air circulation. Reduce humidity."
    else:
        return "📞 Consult local agricultural extension for specific treatment recommendations."

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file:
            filename = secure_filename(file.filename)
            unique_filename = str(uuid.uuid4()) + '_' + filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            
            # Process image
            image = cv2.imread(filepath)
            if image is None:
                return jsonify({'error': 'Invalid image file'}), 400
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (224, 224))
            image = image.astype('float32') / 255.0
            image = np.expand_dims(image, axis=0)
            
            # Predict
            if model_type == "Keras":
                predictions = model_keras.predict(image, verbose=0)
                predicted_class_index = np.argmax(predictions[0])
                confidence = float(np.max(predictions[0]))
                predicted_class = CLASSES[predicted_class_index]
            elif model_type == "TFLite":
                input_details = interpreter.get_input_details()
                output_details = interpreter.get_output_details()
                
                interpreter.set_tensor(input_details[0]['index'], image)
                interpreter.invoke()
                predictions = interpreter.get_tensor(output_details[0]['index'])
                
                predicted_class_index = np.argmax(predictions[0])
                confidence = float(np.max(predictions[0]))
                predicted_class = CLASSES[predicted_class_index]
            else:
                predicted_class = "Model not loaded"
                confidence = 0.0

            
            plant = get_plant_type(predicted_class)
            disease = get_disease_name(predicted_class)
            treatment = get_treatment(predicted_class)
            
            return jsonify({
                'success': True,
                'plant': plant,
                'disease': disease,
                'confidence': confidence,
                'treatment': treatment,
                'filename': unique_filename
            })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)