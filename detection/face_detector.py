"""Face detection: MTCNN (default) with an automatic Haar Cascade fallback.

Both detectors return a list of dicts: {"box": (x, y, w, h), "score": float | None}, sorted left to right.
"""
import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from django.conf import settings

logger = logging.getLogger(__name__)


class HaarDetector:
    """OpenCV Haar Cascade (fast, but weak on side views, glasses and bad lighting)."""

    name = "Haar Cascade"

    def __init__(self, scale_factor=1.1, min_neighbors=5, min_size_ratio=0.05):
        cascade_file = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(str(cascade_file))
        if self.cascade.empty():
            raise RuntimeError(f"Could not load Haar Cascade file: {cascade_file}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size_ratio = min_size_ratio

    def detect(self, rgb_image):
        gray = cv2.equalizeHist(cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY))
        height, width = gray.shape
        min_side = max(30, int(min(height, width) * self.min_size_ratio))
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors,
            minSize=(min_side, min_side),
        )
        if len(faces) == 0:
            return []
        detections = [{"box": tuple(int(v) for v in b), "score": None} for b in np.asarray(faces).tolist()]
        detections.sort(key=lambda d: d["box"][0])
        return detections


class MTCNNDetector:
    """MTCNN (facenet-pytorch): a CNN face detector, much more robust than Haar."""

    name = "MTCNN"

    def __init__(self, min_score=0.90, min_face_size=40):
        import torch
        from facenet_pytorch import MTCNN  # imported here so the app still starts without it

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mtcnn = MTCNN(keep_all=True, device=device, min_face_size=min_face_size, post_process=False)
        self.min_score = min_score

    def detect(self, rgb_image):
        boxes, probs = self.mtcnn.detect(Image.fromarray(rgb_image))
        if boxes is None:
            return []
        height, width = rgb_image.shape[:2]
        detections = []
        for (x1, y1, x2, y2), prob in zip(boxes, probs):
            if prob is None or prob < self.min_score:
                continue
            x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
            x2, y2 = min(width, int(round(x2))), min(height, int(round(y2)))
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue
            detections.append({"box": (x1, y1, x2 - x1, y2 - y1), "score": float(prob)})
        detections.sort(key=lambda d: d["box"][0])
        return detections


@lru_cache(maxsize=1)
def get_face_detector():
    """Create the detector once. Uses settings.FACE_DETECTOR ('mtcnn' or 'haar')."""
    choice = getattr(settings, "FACE_DETECTOR", "mtcnn").lower()
    if choice == "mtcnn":
        try:
            return MTCNNDetector(min_score=getattr(settings, "DETECTION_MIN_SCORE", 0.90))
        except Exception as exc:  # ImportError or any loading problem
            logger.warning("MTCNN is not available (%s). Falling back to Haar Cascade. "
                           "Install it with: pip install facenet-pytorch --no-deps", exc)
    return HaarDetector()
