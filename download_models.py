"""
Download and extract models from GitHub releases on startup
"""
import os
import urllib.request
import zipfile
import sys

def download_models():
    """Download and extract model files from GitHub releases"""
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    # Check if models already exist
    if os.path.exists(os.path.join(models_dir, 'improved_model.pkl')) and \
       os.path.exists(os.path.join(models_dir, 'feature_info.pkl')):
        print("✓ Models already exist")
        return True
    
    zip_url = 'https://github.com/JinxWycman/loan_default_prediction/releases/download/v1.0/models.zip'
    zip_path = os.path.join(models_dir, 'models.zip')
    
    try:
        print("Downloading models.zip...")
        urllib.request.urlretrieve(zip_url, zip_path)
        print("✓ Downloaded models.zip")
        
        print("Extracting models...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(models_dir)
        print("✓ Extracted models")
        
        # Clean up zip file
        os.remove(zip_path)
        print("✓ Setup complete")
        return True
        
    except Exception as e:
        print(f"✗ Failed to download/extract models: {e}")
        return False

if __name__ == "__main__":
    success = download_models()
    sys.exit(0 if success else 1)
