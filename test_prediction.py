import cv2
import numpy as np
import tensorflow as tf
import pickle

model = tf.keras.models.load_model('plant_disease_model.h5')
with open('class_names.pkl', 'rb') as f:
    class_names = pickle.load(f)

image_path = input("Enter image path: ").strip().strip('"').strip("'")

img = cv2.imread(image_path)
if img is None:
    print(f"❌ Cannot load image")
    exit()

# Test 3 methods
img1 = cv2.resize(img, (224, 224)) / 255.0
pred1 = model.predict(np.expand_dims(img1, axis=0), verbose=0)[0]

img2 = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img2 = cv2.resize(img2, (224, 224)) / 255.0
pred2 = model.predict(np.expand_dims(img2, axis=0), verbose=0)[0]

img3 = cv2.resize(img, (224, 224))
pred3 = model.predict(np.expand_dims(img3, axis=0), verbose=0)[0]

print(f"\nBGR + Normalized: {class_names[np.argmax(pred1)]} ({np.max(pred1)*100:.2f}%)")
print(f"RGB + Normalized: {class_names[np.argmax(pred2)]} ({np.max(pred2)*100:.2f}%)")
print(f"BGR + Raw:        {class_names[np.argmax(pred3)]} ({np.max(pred3)*100:.2f}%)")