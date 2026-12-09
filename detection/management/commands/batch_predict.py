"""Run the whole pipeline on a folder of real photos.

Usage:
    python manage.py batch_predict path/to/photos
    python manage.py batch_predict path/to/photos --out results_folder

If a file name contains the true age as `age25` (e.g. `ali_age25.jpg`), the age error is computed too.
Output: annotated images + results.csv (ideal for the real-world test report and screenshots).
"""
import csv
import re
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from PIL import Image

from detection.ai_model import ModelNotReadyError
from detection.pipeline import analyse_rgb
from detection.utils import load_rgb_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
AGE_PATTERN = re.compile(r"age(\d{1,3})", re.IGNORECASE)


class Command(BaseCommand):
    help = "Analyse every JPG/PNG in a folder and write annotated images and results.csv."

    def add_arguments(self, parser):
        parser.add_argument("folder", help="Folder that contains the photos")
        parser.add_argument("--out", default=None, help="Output folder (default: media/batch_results)")

    def handle(self, *args, **opts):
        folder = Path(opts["folder"])
        if not folder.is_dir():
            raise CommandError(f"Folder not found: {folder}")
        out = Path(opts["out"]) if opts["out"] else Path(settings.MEDIA_ROOT) / "batch_results"
        out.mkdir(parents=True, exist_ok=True)

        photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not photos:
            raise CommandError("No JPG/PNG images found in that folder.")

        rows, no_face, low_conf, errors = [], 0, 0, []
        for photo in photos:
            match = AGE_PATTERN.search(photo.stem)
            true_age = int(match.group(1)) if match else None
            try:
                result = analyse_rgb(load_rgb_image(photo), with_thumbnails=False)
            except ModelNotReadyError as exc:
                raise CommandError(str(exc))
            except Exception as exc:
                self.stderr.write(f"{photo.name}: failed ({exc})")
                continue

            if not result["faces"]:
                no_face += 1
                rows.append([photo.name, "", "No face detected", "", "", "", "", true_age or "", ""])
                self.stdout.write(f"{photo.name}: no face detected")
                continue

            Image.fromarray(result["annotated"]).save(out / f"{photo.stem}_result.jpg", quality=92)
            for face in result["faces"]:
                low_conf += face["low_confidence"]
                abs_err = abs(face["age"] - true_age) if (true_age is not None and not face["low_confidence"]) else ""
                if abs_err != "":
                    errors.append(abs_err)
                rows.append([photo.name, face["number"], face["age"], face["gender"], face["confidence"],
                             face["age_spread"], "yes" if face["low_confidence"] else "no",
                             true_age or "", abs_err])
                self.stdout.write(f"{photo.name} face {face['number']}: age {face['age']}, {face['gender']} "
                                  f"({face['confidence']}%)" + ("  [LOW CONFIDENCE: " + ", ".join(face["reasons"]) + "]"
                                                                 if face["low_confidence"] else ""))

        with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "face_no", "pred_age", "pred_gender", "gender_confidence_%",
                             "age_spread", "low_confidence", "true_age", "abs_age_error"])
            writer.writerows(rows)

        self.stdout.write(self.style.SUCCESS(
            f"\nImages: {len(photos)} | no face: {no_face} | low-confidence faces: {low_conf}"
            + (f" | MAE on labelled reliable faces: {sum(errors) / len(errors):.2f} years (n={len(errors)})" if errors else "")
        ))
        self.stdout.write(f"Results saved to: {out}")
