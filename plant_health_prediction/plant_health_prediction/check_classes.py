import json
import tensorflow as tf
import os

# Load model
model_path = 'models/plant_health_model.keras'
model = tf.keras.models.load_model(model_path)
print(f"✅ Model loaded from {model_path}")

# Load class names
class_json = 'models/class_names.json'
if os.path.exists(class_json):
    with open(class_json, 'r') as f:
        class_names = json.load(f)
    print(f"\n📋 Your model has {len(class_names)} classes:")
    print("="*60)
    for i, name in enumerate(class_names[:20]):  # Show first 20
        print(f"{i}: {name}")
    
    # Also show how to parse them
    print("\n" + "="*60)
    print("🔍 Parsing examples:")
    print("="*60)
    for name in class_names[:10]:
        if '___' in name:
            parts = name.split('___')
            plant = parts[0].replace('_', ' ')
            disease = parts[1].replace('_', ' ')
            print(f"Class: {name}")
            print(f"  → Plant: {plant}")
            print(f"  → Disease: {disease}")
            print()
        else:
            print(f"Class: {name} (no separator found)")
else:
    print("❌ class_names.json not found")