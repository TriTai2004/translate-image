from ultralytics import YOLO
import numpy as np
import cv2

# =========================
# MODEL CACHE
# =========================
_yolo_model_cache = {}

# =========================
# YOLO CONFIG (FIX HERE)
# =========================
YOLO_CONFIG = {
    "conf": 0.12,
    "imgsz": 1024,
    "verbose": False
}

# =========================
# LONG IMAGE CONFIG
# =========================
MAX_ASPECT_RATIO = 3.0
MIN_CHUNK_HEIGHT = 800
MAX_CHUNK_HEIGHT = 1500
GUTTER_MIN_HEIGHT = 10
OVERLAP_SIZE = 200
WHITE_THRESHOLD = 245
BLACK_THRESHOLD = 15
IOU_THRESHOLD = 0.5

# =========================
# BLACK BUBBLE CONFIG
# =========================
BLACK_BUBBLE_THRESHOLD = 50
BLACK_BUBBLE_MIN_AREA = 1000
BLACK_BUBBLE_MAX_AREA_RATIO = 0.4
BLACK_BUBBLE_MIN_ASPECT = 0.2
BLACK_BUBBLE_MAX_ASPECT = 5.0


# =========================
# BLACK BUBBLE DETECTION
# =========================
def detect_black_bubbles(image, min_area=None, max_area_ratio=None):
    if min_area is None:
        min_area = BLACK_BUBBLE_MIN_AREA
    if max_area_ratio is None:
        max_area_ratio = BLACK_BUBBLE_MAX_AREA_RATIO

    height, width = image.shape[:2]
    max_area = int(width * height * max_area_ratio)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, BLACK_BUBBLE_THRESHOLD, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        aspect_ratio = w / h if h > 0 else 0
        if aspect_ratio < BLACK_BUBBLE_MIN_ASPECT or aspect_ratio > BLACK_BUBBLE_MAX_ASPECT:
            continue

        rect_area = w * h
        fill_ratio = area / rect_area if rect_area > 0 else 0
        if fill_ratio < 0.3:
            continue

        roi = gray[y:y+h, x:x+w]
        mean_intensity = np.mean(roi)
        if mean_intensity > BLACK_BUBBLE_THRESHOLD + 30:
            continue

        confidence = min(0.8, fill_ratio * (1 - mean_intensity / 255))

        detections.append([x, y, x+w, y+h, confidence, 0])

    return detections


# =========================
# CUT POINT DETECTION
# =========================
def find_safe_cut_points(image, target_height=MAX_CHUNK_HEIGHT):
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    row_means = np.mean(gray, axis=1)
    is_gutter = (row_means > WHITE_THRESHOLD) | (row_means < BLACK_THRESHOLD)

    gutter_regions = []
    start = None

    for i, val in enumerate(is_gutter):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= GUTTER_MIN_HEIGHT:
                gutter_regions.append((start, i, (start + i) // 2))
            start = None

    if start is not None and height - start >= GUTTER_MIN_HEIGHT:
        gutter_regions.append((start, height, (start + height) // 2))

    cut_points = []
    last_cut = 0

    for start, end, center in gutter_regions:
        if center - last_cut >= MIN_CHUNK_HEIGHT:
            if center - last_cut >= target_height * 0.7:
                cut_points.append(center)
                last_cut = center

    return cut_points


# =========================
# IOU + DEDUP
# =========================
def calculate_iou(box1, box2):
    x1_1, y1_1, x2_1, y2_1 = box1[:4]
    x1_2, y1_2, x2_2, y2_2 = box2[:4]

    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0

    inter = (xi2 - xi1) * (yi2 - yi1)

    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)

    return inter / (area1 + area2 - inter)


def remove_duplicate_detections(detections):
    detections = sorted(detections, key=lambda x: x[4], reverse=True)

    keep = []
    while detections:
        best = detections.pop(0)
        keep.append(best)

        detections = [
            d for d in detections
            if calculate_iou(best, d) < IOU_THRESHOLD
        ]

    return keep


# =========================
# CHUNK DETECTION
# =========================
def detect_bubbles_on_chunks(model, image, cut_points):
    height = image.shape[0]
    boundaries = [0] + cut_points + [height]

    all_dets = []

    for i in range(len(boundaries) - 1):
        y1, y2 = boundaries[i], boundaries[i + 1]
        chunk = image[y1:y2]

        if chunk.shape[0] < 50:
            continue

        results = model(chunk, **YOLO_CONFIG)[0]
        dets = results.boxes.data.tolist()

        for d in dets:
            d[1] += y1
            d[3] += y1
            all_dets.append(d)

    return remove_duplicate_detections(all_dets)


# =========================
# FALLBACK SLICE
# =========================
def detect_bubbles_with_fallback(model, image):
    h = image.shape[0]
    y = 0
    all_dets = []

    while y < h:
        y2 = min(y + MAX_CHUNK_HEIGHT, h)
        chunk = image[y:y2]

        if chunk.shape[0] < 50:
            break

        results = model(chunk, **YOLO_CONFIG)[0]
        dets = results.boxes.data.tolist()

        for d in dets:
            d[1] += y
            d[3] += y
            all_dets.append(d)

        y = y2 - OVERLAP_SIZE

        if y2 >= h:
            break

    return remove_duplicate_detections(all_dets)


# =========================
# MAIN FUNCTION
# =========================
def detect_bubbles(model_path, image_input, enable_black_bubble=True):
    global _yolo_model_cache

    if model_path not in _yolo_model_cache:
        print("Loading model...")
        _yolo_model_cache[model_path] = YOLO(model_path)

    model = _yolo_model_cache[model_path]

    if isinstance(image_input, str):
        image = cv2.imread(image_input)
    else:
        image = image_input

    if image is None:
        return []

    h, w = image.shape[:2]
    ratio = h / w

    # YOLO detect
    if ratio > MAX_ASPECT_RATIO:
        cut_points = find_safe_cut_points(image)

        if cut_points:
            yolo_dets = detect_bubbles_on_chunks(model, image, cut_points)
        else:
            yolo_dets = detect_bubbles_with_fallback(model, image)
    else:
        results = model(image, **YOLO_CONFIG)[0]
        yolo_dets = results.boxes.data.tolist()

    # BLACK BUBBLE
    black_dets = detect_black_bubbles(image) if enable_black_bubble else []

    for d in yolo_dets:
        d.append(0)
    for d in black_dets:
        d.append(1)

    merged = remove_duplicate_detections(yolo_dets + black_dets)

    return merged


# =========================
# CLEAR CACHE
# =========================
def clear_model_cache():
    global _yolo_model_cache
    _yolo_model_cache.clear()