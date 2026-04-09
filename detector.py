import cv2
import numpy as np
from ultralytics import YOLO
import math

# Load YOLOv8 model (downloads automatically)
model = YOLO("yolov8n.pt")

def estimate_dimensions(box, ref_pixel_per_mm=2.0):
    """Estimate real-world dimensions from bounding box"""
    x1, y1, x2, y2 = box
    width_px = x2 - x1
    height_px = y2 - y1
    width_mm = width_px / ref_pixel_per_mm
    height_mm = height_px / ref_pixel_per_mm
    area_mm2 = width_mm * height_mm
    diagonal_mm = math.sqrt(width_mm**2 + height_mm**2)
    return {
        "width_mm": round(width_mm, 2),
        "height_mm": round(height_mm, 2),
        "area_mm2": round(area_mm2, 2),
        "diagonal_mm": round(diagonal_mm, 2),
        "width_px": int(width_px),
        "height_px": int(height_px)
    }

def detect_image(image_path, ref_pixel_per_mm=2.0):
    """Detect objects in image and return metrics"""
    img = cv2.imread(image_path)
    results = model(img, verbose=False)[0]

    detections = []
    annotated = img.copy()

    for i, box in enumerate(results.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = model.names[cls]
        dims = estimate_dimensions((x1, y1, x2, y2), ref_pixel_per_mm)

        detections.append({
            "piece_id": i + 1,
            "label": label,
            "confidence": round(conf * 100, 2),
            **dims
        })

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, f"#{i+1} {label} {conf:.0%}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 2)
        cv2.putText(annotated, f"{dims['width_mm']}x{dims['height_mm']}mm",
                    (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 0), 1)

    return detections, annotated

def detect_video(video_path, ref_pixel_per_mm=2.0):
    """Analyze video and calculate pieces per minute"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 1

    frame_counts = []
    frame_num = 0

    while cap.read()[0]:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_num % int(fps) == 0:  # sample every second
            results = model(frame, verbose=False)[0]
            frame_counts.append(len(results.boxes))
        frame_num += 1

    cap.release()

    avg_pieces = np.mean(frame_counts) if frame_counts else 0
    pieces_per_min = avg_pieces * 60 / (duration_sec / len(frame_counts) if frame_counts else 1)

    return {
        "duration_sec": round(duration_sec, 2),
        "fps": round(fps, 2),
        "avg_pieces_per_frame": round(avg_pieces, 2),
        "pieces_per_minute": round(pieces_per_min, 2),
        "total_frames_analyzed": len(frame_counts)
    }