import kagglehub
import shutil
import os

print("="*60)
print("📥 DOWNLOADING PLANTVILLAGE DATASET")
print("="*60)

# Download the dataset
print("\nDownloading dataset (4 GB)... This may take several minutes.")
path = kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")

print(f"\n✅ Dataset downloaded to: {path}")

# Move to plantvillage folder in current directory
destination = "plantvillage"
if os.path.exists(destination):
    print(f"⚠️ {destination} already exists, removing...")
    shutil.rmtree(destination)

shutil.move(path, destination)
print(f"✅ Dataset moved to {destination}/")

# List contents
print("\n📁 Dataset contents:")
for item in os.listdir(destination)[:10]:
    print(f"   - {item}")