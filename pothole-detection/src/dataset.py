import os
from pathlib import Path

class Dataset:
    def __init__(self, zip_path: str, extract_path: str):
        """Initialize Dataset with paths."""
        self.zip_path = zip_path
        self.extract_path = extract_path

    def prepare(self) -> bool:
        """Verifies dataset is properly extracted and ready to use."""
        print("--- Step 1: Preparing Dataset ---")
        
        if not os.path.exists(self.extract_path):
            print(f"❌ ERROR: Dataset extract path does not exist: '{self.extract_path}'")
            return False
            
        yaml_path = os.path.join(self.extract_path, "pothole.yaml")
        if not os.path.exists(yaml_path):
            print(f"❌ ERROR: YAML file not found at '{yaml_path}'")
            return False
            
        # Check for train/valid directories
        train_dir = os.path.join(self.extract_path, "train")
        valid_dir = os.path.join(self.extract_path, "valid")
        
        if not os.path.exists(train_dir) or not os.path.exists(valid_dir):
            print(f"❌ ERROR: Training or validation directories missing")
            return False
            
        print("✅ Dataset verified and ready to use!")
        return True