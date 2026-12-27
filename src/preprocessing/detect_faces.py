"""Face detection wrapper with center-crop fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


def detect_face_bbox(
    image: np.ndarray,
) -> Optional[tuple[int, int, int, int]]:
    """Detect the largest face bounding box in an OpenCV BGR image."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda b: b[2] * b[3])


def crop_face(
    image_path: str | Path,
    output_size: int = 224,
    return_bbox: bool = False,
):
    """Crop the face region from an image and resize."""
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    bbox = detect_face_bbox(img_bgr)
    fallback_used = False
    box = None

    if bbox is not None:
        x, y, w, h = bbox
        box = {"x": int(x), "y": int(y), "w": int(w), "h": int(h),
               "img_w": int(img_bgr.shape[1]), "img_h": int(img_bgr.shape[0])}
        pad = int(max(w, h) * 0.2)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_bgr.shape[1], x + w + pad)
        y2 = min(img_bgr.shape[0], y + h + pad)
        crop_bgr = img_bgr[y1:y2, x1:x2]
    else:
        fallback_used = True
        h, w = img_bgr.shape[:2]
        side = min(h, w)
        y1, x1 = (h - side) // 2, (w - side) // 2
        crop_bgr = img_bgr[y1:y1 + side, x1:x1 + side]

    resized = cv2.resize(crop_bgr, (output_size, output_size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    if return_bbox:
        return rgb, fallback_used, box
    return rgb, fallback_used
