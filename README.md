**🌿 Plant Health Prediction via Leaf Image using AI/ML
📌 Project Overview**

This project uses Machine Learning / Deep Learning to detect plant health from leaf images.
It classifies whether a plant is healthy or diseased based on image input.

**The system includes:**

Image preprocessing
Trained ML/DL model
Web interface for prediction (Flask UI)
🚀 Features
📷 Upload leaf image
🔍 Predict plant disease
📊 Analyze results
🌐 Simple and interactive UI
⚡ Fast inference using trained model

**How to Run the Project**
**🔹 Step 1: Clone the Repository**

Open terminal / Git Bash and run:

git clone https://github.com/Akanksha-more01/Plant-Health-Prediction-via-Leaf-Image-using-AI-ML.git
cd Plant-Health-Prediction-via-Leaf-Image-using-AI-ML

**🔹 Step 2: Create Virtual Environment**
python -m venv venv

**🔹 Step 3: Activate Virtual Environment**
👉 On Windows:
venv\Scripts\activate
👉 On Linux / Mac:
source venv/bin/activate

**🔹 Step 4: Install Required Packages**
pip install -r requirements.txt

**🔹 Step 5: Check Model File**

Make sure your model exists here:

models/plant_health_model.tflite

or

models/plant_health_model.keras

⚠️ If missing → your app will give error

**🔹 Step 6: Run the Application**
python app.py

**🔹 Step 7: Open in Browser**

Go to:

http://127.0.0.1:5000/

**🔹 Step 8: Use the App**
Upload a leaf image 🌿
Click Predict / Analyze
View result 📊
⚠️ Common Errors & Fix
❌ Model not found error

👉 Fix path in app.py:

model_path = "models/plant_health_model.tflite"
❌ Module not found
pip install -r requirements.txt
❌ Port already in use
python app.py --port=5001
✅ Done!

Your project should now run successfully 🎉
