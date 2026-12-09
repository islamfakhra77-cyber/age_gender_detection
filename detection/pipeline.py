"""The full analysis pipeline shared by the web view and the batch command."""
from django.conf import settings

from .ai_model import get_predictor
from .face_detector import get_face_detector
from .utils import crop_face, draw_faces, pil_to_data_uri


def low_confidence_reasons(detection, prediction):
    """Return a list of reasons why this result should not be trusted (empty = reliable)."""
    reasons = []
    _, _, w, h = detection["box"]
    if min(w, h) < settings.MIN_FACE_PX:
        reasons.append("face is too small")
    if prediction["confidence"] < settings.GENDER_CONFIDENCE_MIN:
        reasons.append("gender is uncertain")
    if prediction["age_spread"] > settings.AGE_SPREAD_MAX:
        reasons.append("age estimates are unstable")
    return reasons


def analyse_rgb(rgb, with_thumbnails=True):
    """Detect faces, predict age/gender, and draw the annotated image.

    Returns {"faces": [...], "annotated": ndarray | None, "detector": str}.
    Raises ModelNotReadyError if best_model.pt is missing.
    """
    detector = get_face_detector()
    detections = detector.detect(rgb)
    if not detections:
        return {"faces": [], "annotated": None, "detector": detector.name}

    crops = [crop_face(rgb, d["box"]) for d in detections]
    predictions = get_predictor().predict(crops)

    faces, labels, low_flags = [], [], []
    for number, (det, crop, pred) in enumerate(zip(detections, crops, predictions), start=1):
        reasons = low_confidence_reasons(det, pred)
        low = bool(reasons)
        faces.append({
            "number": number,
            "box": det["box"],
            "detection_score": det["score"],
            "age": pred["age"],
            "gender": pred["gender"],
            "confidence": round(pred["confidence"] * 100, 1),
            "confidence_int": int(round(pred["confidence"] * 100)),
            "age_spread": round(pred["age_spread"], 1),
            "low_confidence": low,
            "reasons": reasons,
            "thumb": pil_to_data_uri(crop) if with_thumbnails else None,
        })
        labels.append(f"Face {number}: Low confidence" if low else f"Face {number}: {pred['gender']}, {pred['age']}")
        low_flags.append(low)

    annotated = draw_faces(rgb, [d["box"] for d in detections], labels, low_flags)
    return {"faces": faces, "annotated": annotated, "detector": detector.name}
