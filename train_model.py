import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import json
import shutil

print("=" * 60)
print("🌿 PLANT DISEASE DETECTION - TRAINING")
print("=" * 60)

# Set the correct path to your dataset
DATASET_PATH = "extracted_data/plant_health_prediction/data/raw"

print(f"📁 Data path: {DATASET_PATH}")

# Check if path exists
if not os.path.exists(DATASET_PATH):
    print(f"❌ Path not found: {DATASET_PATH}")
    exit()

# Get class names
class_names = sorted([d for d in os.listdir(DATASET_PATH) 
                      if os.path.isdir(os.path.join(DATASET_PATH, d))])

print(f"\n📊 Found {len(class_names)} disease classes:")
for i, name in enumerate(class_names[:15]):
    print(f"   {i+1}. {name}")
if len(class_names) > 15:
    print(f"   ... and {len(class_names)-15} more")

if len(class_names) == 0:
    print("\n❌ No class folders found!")
    exit()

# Save class names
os.makedirs('models', exist_ok=True)
with open('models/class_names.json', 'w') as f:
    json.dump(class_names, f)
print("\n✅ Saved class names to models/class_names.json")

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

# Data augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

print("\n🔄 Loading training data...")
train_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

print("\n🔄 Loading validation data...")
val_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print(f"\n✅ Training samples: {train_generator.samples}")
print(f"✅ Validation samples: {val_generator.samples}")

# Build the model
print("\n🏗️ Building CNN model...")
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(256, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train the model
print("\n🚀 Starting training...")
print("=" * 60)
print("⏱️ This will take 30-45 minutes...")
print("=" * 60)

history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=val_generator,
    validation_steps=val_generator.samples // BATCH_SIZE,
    verbose=1
)

# Save the model
print("\n💾 Saving model...")
model.save('models/plant_health_model.keras')
print("✅ Model saved to models/plant_health_model.keras")

# Also copy to app directory
app_models_path = "plant_health_prediction/plant_health_prediction/models"
os.makedirs(app_models_path, exist_ok=True)
shutil.copy('models/plant_health_model.keras', f'{app_models_path}/plant_health_model.keras')
shutil.copy('models/class_names.json', f'{app_models_path}/class_names.json')
print(f"✅ Model copied to {app_models_path}")

# Final results
final_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)
print(f"📊 Training Accuracy: {final_acc:.2%}")
print(f"📊 Validation Accuracy: {final_val_acc:.2%}")
print("\n🎉 You can now run the app with: cd plant_health_prediction/plant_health_prediction && python app.py")
print("=" * 60)