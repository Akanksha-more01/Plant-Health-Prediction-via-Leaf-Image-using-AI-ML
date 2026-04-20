# test_preprocessing.py
import cv2
import numpy as np
import matplotlib.pyplot as plt

def preprocess_image(image_path):
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Cannot load: {image_path}")
        return None
    
    print(f"Original shape: {img.shape}")
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize
    img_resized = cv2.resize(img_rgb, (224, 224))
    print(f"After resize: {img_resized.shape}")
    
    # Normalize (check if this matches training)
    img_normalized = img_resized / 255.0
    print(f"Pixel range: [{img_normalized.min():.2f}, {img_normalized.max():.2f}]")
    
    # Display
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(img_rgb)
    plt.title("Original")
    plt.subplot(1, 3, 2)
    plt.imshow(img_resized)
    plt.title("Resized (224x224)")
    plt.subplot(1, 3, 3)
    plt.imshow(img_normalized)
    plt.title("Normalized")
    plt.show()
    
    return img_normalized

# Test with your image
image_path = input("Enter image path: ").strip().strip('"').strip("'")
preprocess_image(image_path)