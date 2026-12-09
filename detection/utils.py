"""Helper functions: image loading, cropping, drawing and saving."""
import base64
import io
import uuid
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings
from PIL import Image, ImageOps

MAX_SIDE = 1280      # large photos are down-scaled so detection stays fast
FACE_MARGIN = 0.15   # extra context around the Haar box (UTKFace crops include a bit of forehead/chin)
PALETTE = [  # RGB colours used for the boxes
    (46, 204, 113), (52, 152, 219), (231, 76, 60),
    (241, 196, 15), (155, 89, 182), (26, 188, 156),
]


def load_rgb_image(path):
    """Open an image, fix phone-camera rotation, convert to RGB and cap its size."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size
        scale = MAX_SIDE / max(width, height)
        if scale < 1:
            img = img.resize((int(width * scale), int(height * scale)), Image.LANCZOS)
        return np.array(img)


def crop_face(rgb_image, box, margin=FACE_MARGIN):
    """Crop a face (with a small margin) and return it as a PIL image."""
    x, y, w, h = box
    img_h, img_w = rgb_image.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(img_w, x + w + mx), min(img_h, y + h + my)
    return Image.fromarray(rgb_image[y0:y1, x0:x1])


LOW_CONFIDENCE_COLOR = (243, 156, 18)  # orange


def draw_faces(rgb_image, boxes, labels, low_flags=None):
    """Draw bounding boxes with labels; low-confidence faces are drawn in orange. Returns a new RGB array."""
    low_flags = low_flags or [False] * len(boxes)
    canvas = np.ascontiguousarray(rgb_image.copy())
    img_h, img_w = canvas.shape[:2]
    thickness = max(2, round(min(img_h, img_w) / 250))
    text_thickness = max(1, thickness - 1)
    font_scale = max(0.5, min(img_h, img_w) / 1000)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for i, ((x, y, w, h), label, low) in enumerate(zip(boxes, labels, low_flags)):
        color = LOW_CONFIDENCE_COLOR if low else PALETTE[i % len(PALETTE)]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness)

        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
        box_h = text_h + baseline + 6
        top = y - box_h if y - box_h >= 0 else y  # keep the label inside the image
        cv2.rectangle(canvas, (x, top), (x + text_w + 8, top + box_h), color, -1)
        cv2.putText(canvas, label, (x + 4, top + text_h + 2), font, font_scale,
                    (255, 255, 255), text_thickness, cv2.LINE_AA)
    return canvas


def save_result_image(rgb_image):
    """Save the annotated image under MEDIA_ROOT/results and return its relative path."""
    results_dir = Path(settings.MEDIA_ROOT) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.jpg"
    Image.fromarray(rgb_image).save(results_dir / filename, format="JPEG", quality=92)
    return f"results/{filename}"


def pil_to_data_uri(img, size=128):
    """Small base64 thumbnail so the face crop can be shown inline in HTML."""
    thumb = img.copy()
    thumb.thumbnail((size, size))
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
