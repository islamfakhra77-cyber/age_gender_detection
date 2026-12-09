"""Upload form with strict validation (type, content and size)."""
from django import forms
from django.conf import settings
from django.core.validators import FileExtensionValidator

ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png"]
ALLOWED_FORMATS = {"JPEG", "PNG"}  # Pillow format names


class ImageUploadForm(forms.Form):
    image = forms.ImageField(
        label="Face image",
        validators=[FileExtensionValidator(allowed_extensions=ALLOWED_EXTENSIONS)],
        widget=forms.FileInput(
            attrs={
                "class": "d-none",
                "id": "id_image",
                "accept": ".jpg,.jpeg,.png,image/jpeg,image/png",
            }
        ),
        error_messages={
            "required": "Please choose an image to upload.",
            "invalid_image": "The file is not a valid image. Please upload a JPG, JPEG or PNG photo.",
        },
    )

    def clean_image(self):
        image = self.cleaned_data["image"]

        max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if image.size > max_bytes:
            raise forms.ValidationError(
                f"The image is too large. Maximum allowed size is {settings.MAX_UPLOAD_SIZE_MB} MB."
            )

        # forms.ImageField has already opened the file with Pillow; double-check the real format.
        pil_format = getattr(getattr(image, "image", None), "format", None)
        if pil_format not in ALLOWED_FORMATS:
            raise forms.ValidationError("Only JPG, JPEG and PNG images are supported.")
        return image
