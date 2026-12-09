from django.db import models


class UploadedImage(models.Model):
    """Keeps a record of every image uploaded for analysis."""

    image = models.ImageField(upload_to="uploads/")
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Upload #{self.pk} ({self.uploaded_at:%Y-%m-%d %H:%M})"
