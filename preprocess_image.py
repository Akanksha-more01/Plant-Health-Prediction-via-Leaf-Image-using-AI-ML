import cv2
import numpy as np
import os

def preprocess_like_plantvillage(image_path, output_path=None):
    """
    Preprocess image to match PlantVillage dataset format
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Could not read image: {image_path}")
        return None
    
    # Convert to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Get dimensions
    h, w = img.shape[:2]
    
    # Center crop to square (like PlantVillage)
    min_dim = min(h, w)
    center_y, center_x = h//2, w//2
    crop_size = min_dim
    start_y = center_y - crop_size//2
    start_x = center_x - crop_size//2
    img_cropped = img[start_y:start_y+crop_size, start_x:start_x+crop_size]
    
    # Resize to 224x224
    img_resized = cv2.resize(img_cropped, (224, 224))
    
    # Enhance contrast
    lab = cv2.cvtColor(cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    if output_path:
        # Save preprocessed image
        cv2.imwrite(output_path, cv2.cvtColor(img_enhanced, cv2.COLOR_RGB2BGR))
        print(f"✅ Preprocessed image saved to: {output_path}")
    
    return img_enhanced

# Example usage
if __name__ == "__main__":
    image_path = input("Drag and drop your image: ").strip().strip('"')
    
    if os.path.exists(image_path):
        # Create output path
        name, ext = os.path.splitext(image_path)
        output_path = f"{name}_preprocessed{ext}"
        
        # Preprocess
        preprocessed = preprocess_like_plantvillage(image_path, output_path)
        
        print("\n📸 Now upload the preprocessed image to your app!")
        print(f"📍 File saved at: {output_path}")
    else:
        print("❌ Image not found!")