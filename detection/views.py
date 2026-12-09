"""Views: home page (upload form) and prediction/results page."""
import logging

from django.conf import settings
from django.contrib import messages
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from .ai_model import ModelNotReadyError
from .forms import ImageUploadForm
from .models import UploadedImage
from .pipeline import analyse_rgb
from .utils import load_rgb_image, save_result_image

logger = logging.getLogger(__name__)


def home(request):
    """Landing page with the upload card."""
    return render(request, "home.html", {"form": ImageUploadForm(), "max_mb": settings.MAX_UPLOAD_SIZE_MB})


@require_POST
def predict(request):
    """Validate the upload, run the pipeline and show the results."""
    form = ImageUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        for error_list in form.errors.values():
            for error in error_list:
                messages.error(request, error)
        return redirect("detection:home")

    record = UploadedImage.objects.create(image=form.cleaned_data["image"])

    try:
        rgb = load_rgb_image(record.image.path)
    except Exception:
        logger.exception("Could not read uploaded image")
        record.delete()
        messages.error(request, "We could not read that image. Please try a different file.")
        return redirect("detection:home")

    try:
        result = analyse_rgb(rgb)
    except ModelNotReadyError as exc:
        messages.error(request, str(exc))
        return redirect("detection:home")
    except Exception:
        logger.exception("Analysis failed")
        messages.error(request, "Something went wrong while analysing the image. Check the server console for details.")
        return redirect("detection:home")

    if not result["faces"]:
        return render(request, "result.html", {
            "no_faces": True, "original_url": record.image.url, "detector": result["detector"],
        })

    result_url = f"{settings.MEDIA_URL}{save_result_image(result['annotated'])}"
    return render(request, "result.html", {
        "no_faces": False,
        "result_url": result_url,
        "faces": result["faces"],
        "face_count": len(result["faces"]),
        "reliable_count": sum(1 for f in result["faces"] if not f["low_confidence"]),
        "detector": result["detector"],
    })
