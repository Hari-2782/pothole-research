import cv2
import collections
from ultralytics import YOLO
import os
from pathlib import Path
import csv
import pickle
import time

from src.config import CONFIDENCE_THRESHOLD, N_FRAMES_BUFFER, K_PERSISTENCE_THRESHOLD


def _scalar_float(x):
    try:
        return float(x.item())
    except Exception:
        return float(x)


def _scalar_int(x):
    try:
        return int(x.item())
    except Exception:
        return int(x)


def load_model(model_path: str):
    """
    Load the trained YOLO model from the specified path.

    Args:
        model_path (str): The path to the trained model weights.

    Returns:
        model: The loaded YOLO model.
    """
    model = YOLO(model_path)
    return model


def save_results(results, output_path):
    """
    Save the inference results to the specified output path (pickle + csv).

    Args:
        results: The inference results list to save.
        output_path (str): The path to save the results (without extension).
    """
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # pickle
    with open(str(p.with_suffix('.pkl')), 'wb') as f:
        pickle.dump(results, f)

    # csv (flat)
    csv_path = str(p.with_suffix('.csv'))
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame_idx', 'class', 'conf', 'x1', 'y1', 'x2', 'y2'])
        for item in results:
            fi = item['frame_idx']
            for d in item['detections']:
                writer.writerow([fi, d['class'], d['conf'], d['bbox']
                                [0], d['bbox'][1], d['bbox'][2], d['bbox'][3]])


def run_inference(model_path: str, video_path: str, output_video_path: str = None, max_frames: int = None):
    """Runs inference on video with recurrent validation filter and saves annotated video + results."""
    print("\n--- Step 4: Testing Model on Video ---")
    if not os.path.exists(video_path):
        print(f"❌ ERROR: Test video not found at '{video_path}'")
        return

    # prepare output paths
    run_dir = Path("notebooks/pothole_project/pothole_detection_run")
    run_dir.mkdir(parents=True, exist_ok=True)
    if output_video_path is None:
        output_video_path = str(run_dir / "inference_output.mp4")
    results_out_base = str(run_dir / f"inference_results_{int(time.time())}")

    # load model
    try:
        model = load_model(str(model_path))
    except Exception as e:
        print("❌ ERROR: Failed to load model:", e)
        return

    # try to get class names
    try:
        names = model.names
    except Exception:
        names = getattr(getattr(model, 'model', None), 'names', None)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width == 0 or height == 0:
        # read a frame to determine shape
        ret, frame0 = cap.read()
        if not ret:
            print("❌ ERROR: Unable to read frames from video.")
            cap.release()
            return
        height, width = frame0.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    detection_buffer = collections.deque(maxlen=N_FRAMES_BUFFER)
    results_list = []
    frame_count = 0
    processed = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if max_frames is not None and processed >= max_frames:
            break

        try:
            results = model(frame, verbose=False)
        except Exception as e:
            print(f"Warning: model failed on frame {frame_count}: {e}")
            results = []

        pothole_detected_in_frame = False
        frame_detections = []

        for r in results:
            boxes = getattr(r, 'boxes', None)
            if boxes is None:
                continue
            for box in boxes:
                try:
                    conf = _scalar_float(box.conf)
                except Exception:
                    conf = None
                if conf is None or conf < CONFIDENCE_THRESHOLD:
                    continue

                pothole_detected_in_frame = True

                # get class id
                try:
                    cls_id = _scalar_int(box.cls)
                except Exception:
                    cls_id = None

                # get bbox coords
                try:
                    xy = box.xyxy.tolist()
                    if isinstance(xy[0], list):
                        xy = xy[0]
                    coords = [int(round(v)) for v in xy]
                except Exception:
                    # fallback
                    coords = [int(round(v))
                              for v in box.xyxy.cpu().numpy().reshape(-1).tolist()]

                x1, y1, x2, y2 = coords[:4]
                # draw
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                class_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else (
                    names[cls_id] if names and cls_id is not None and cls_id < len(names) else str(cls_id))
                label = f"{class_name} {conf:.2f}"
                cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                frame_detections.append({
                    'class': class_name,
                    'conf': round(conf, 4),
                    'bbox': [x1, y1, x2, y2]
                })

        detection_buffer.append(pothole_detected_in_frame)
        if detection_buffer.count(True) >= K_PERSISTENCE_THRESHOLD:
            cv2.putText(frame, "!!! CONFIRMED POTHOLE !!!", (50, 50),
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)

        # write annotated frame to output video
        writer.write(frame)

        # collect per-frame results
        results_list.append({
            'frame_idx': frame_count,
            'detections': frame_detections
        })

        processed += 1

    cap.release()
    writer.release()

    # save results
    save_results(results_list, results_out_base)

    print(f"✅ Video processing finished. Processed {processed} frames.")
    print(f"Annotated video saved to: {output_video_path}")
    print(f"Results saved to: {results_out_base}.pkl/.csv")
