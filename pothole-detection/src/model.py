import os
from ultralytics import YOLO

class YOLOModel:
    def __init__(self, model_type: str):
        self.model_type = model_type
        self.model = YOLO(model_type)

    def train(self, yaml_path: str, epochs: int, batch_size: int) -> str:
        """Trains the YOLOv8 model."""
        print("\n--- Step 2: Starting Model Training ---")
        print(f"🧠 Model: {self.model_type}, Epochs: {epochs}, Batch Size: {batch_size}")

        results = self.model.train(
            data=yaml_path,
            epochs=epochs,
            imgsz=640,
            batch=batch_size,
            optimizer='AdamW',
            project='pothole_project',
            name='pothole_detection_run',
            exist_ok=True
        )

        best_model_path = results.save_dir / 'weights' / 'best.pt'
        print(f"🏆 Best model saved at: {best_model_path}")
        return str(best_model_path)