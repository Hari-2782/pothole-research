from ultralytics import YOLO
import os

def calculate_metrics(predictions, ground_truths):
    """
    Calculate precision, recall, and mean Average Precision (mAP) for the model predictions.

    Args:
        predictions (list): List of predicted bounding boxes and scores.
        ground_truths (list): List of ground truth bounding boxes.

    Returns:
        dict: A dictionary containing precision, recall, and mAP values.
    """
    # Initialize counters
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    # Calculate true positives, false positives, and false negatives
    for pred in predictions:
        if pred in ground_truths:
            true_positives += 1
        else:
            false_positives += 1

    for gt in ground_truths:
        if gt not in predictions:
            false_negatives += 1

    # Calculate precision and recall
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0

    # Calculate mAP (mean Average Precision)
    # This is a placeholder for actual mAP calculation logic
    mAP = (precision + recall) / 2  # Simplified for demonstration

    return {
        'precision': precision,
        'recall': recall,
        'mAP': mAP
    }

def validate_model(model_path: str):
    """Validates the trained model and prints performance metrics."""
    print("\n--- Step 3: Validating Model Performance ---")
    if not os.path.exists(model_path):
        print(f"❌ ERROR: Model file not found at '{model_path}'")
        return

    model = YOLO(model_path)
    metrics = model.val()

    print("\n--- Validation Metrics Summary ---")
    recall = metrics.box.r[0] * 100
    print(f"✅ Recall: {recall:.2f}%")
    
    precision = metrics.box.p[0] * 100
    print(f"✅ Precision: {precision:.2f}%")
    
    map50_95 = metrics.box.map * 100
    print(f"✅ mAP50-95: {map50_95:.2f}%")