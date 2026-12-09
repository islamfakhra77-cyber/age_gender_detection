"""Loads the trained age/gender model and runs inference.

IMPORTANT: `build_backbone`, `AgeGenderNet` and the preprocessing must stay IDENTICAL to the
training notebook (notebooks/age_gender_training_v3.ipynb), otherwise the weights will not load
or the predictions will be wrong.
"""
import json
import logging
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms

from django.conf import settings

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "backbone": "mobilenet_v2",   # old checkpoints (v1/v2) have no 'backbone' key and used MobileNetV2
    "img_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "age_scale": 100.0,
    "min_age": 1,
    "max_age": 100,
    "dropout": 0.3,
    "hidden_dim": 256,
    "class_mapping": {"0": "Male", "1": "Female"},
}


class ModelNotReadyError(Exception):
    """Raised when best_model.pt is missing or cannot be loaded."""


def build_backbone(name, pretrained):
    """Return (feature_extractor, number_of_output_channels)."""
    if name == "mobilenet_v2":
        w = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        return models.mobilenet_v2(weights=w).features, 1280
    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        return models.efficientnet_b0(weights=w).features, 1280
    if name == "efficientnet_b2":
        w = models.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        return models.efficientnet_b2(weights=w).features, 1408
    raise ValueError(f"Unknown backbone: {name}")


class AgeGenderNet(nn.Module):
    """Pretrained backbone with an age regression head and a gender classification head."""

    def __init__(self, backbone="mobilenet_v2", pretrained=False, dropout=0.3, hidden_dim=256):
        super().__init__()
        self.features, in_features = build_backbone(backbone, pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.age_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_features, hidden_dim), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.gender_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_features, hidden_dim), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 2))

    def forward(self, x):
        x = self.flatten(self.pool(self.features(x)))
        return self.age_head(x).squeeze(1), self.gender_head(x)


class AgeGenderPredictor:
    """Loads best_model.pt once and predicts age + gender for face crops."""

    def __init__(self, model_path, config_path):
        model_path, config_path = Path(model_path), Path(config_path)
        if not model_path.exists():
            raise ModelNotReadyError(
                f"Trained model not found at '{model_path}'. Train the model with the notebook in "
                "Google Colab, then copy best_model.pt into the 'model' folder."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ModelNotReadyError(f"Could not read '{model_path.name}': {exc}") from exc

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict, checkpoint_config = checkpoint["model_state_dict"], checkpoint.get("config", {})
        else:
            state_dict, checkpoint_config = checkpoint, {}

        file_config = {}
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                file_config = json.load(f)
        # Priority: checkpoint > model_config.json > defaults
        self.config = {**DEFAULT_CONFIG, **file_config, **checkpoint_config}
        if "backbone" not in checkpoint_config and "backbone" not in file_config:
            self.config["backbone"] = "mobilenet_v2"

        try:
            self.model = AgeGenderNet(self.config["backbone"], pretrained=False,
                                      dropout=self.config["dropout"], hidden_dim=self.config["hidden_dim"])
            self.model.load_state_dict(state_dict)
        except (RuntimeError, ValueError) as exc:
            raise ModelNotReadyError(
                f"best_model.pt does not match the architecture '{self.config['backbone']}' in ai_model.py. "
                f"Details: {exc}"
            ) from exc
        self.model.to(self.device).eval()

        size = self.config["img_size"]
        self.transform = transforms.Compose([       # same as the validation/test transform in the notebook
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(self.config["mean"], self.config["std"]),
        ])
        self.class_names = {int(k): v for k, v in self.config["class_mapping"].items()}
        logger.info("Model '%s' loaded from %s on %s", self.config["backbone"], model_path, self.device)

    @torch.inference_mode()
    def predict(self, face_images):
        """Predict for a list of PIL face crops.

        Uses flip test-time augmentation: every face is predicted twice (original + mirrored) and the
        results are averaged. The difference between both age estimates (`age_spread`) is a cheap
        uncertainty signal used by the app's low-confidence fallback.
        """
        if not face_images:
            return []

        x = torch.stack([self.transform(img.convert("RGB")) for img in face_images]).to(self.device)
        n = x.size(0)
        age_out, gender_logits = self.model(torch.cat([x, torch.flip(x, dims=[3])]))

        ages = age_out.float() * self.config["age_scale"]
        age_a, age_b = ages[:n], ages[n:]
        age = ((age_a + age_b) / 2).clamp(self.config["min_age"], self.config["max_age"])
        spread = (age_a - age_b).abs()

        probs = torch.softmax(gender_logits.float(), dim=1)
        probs = (probs[:n] + probs[n:]) / 2
        confidence, class_ids = probs.max(dim=1)

        return [
            {"age": int(round(a)), "gender": self.class_names.get(c, str(c)),
             "confidence": float(p), "age_spread": float(s)}
            for a, c, p, s in zip(age.tolist(), class_ids.tolist(), confidence.tolist(), spread.tolist())
        ]


@lru_cache(maxsize=1)
def get_predictor():
    """Load the model on first use; a failed load is not cached, so the next request retries."""
    return AgeGenderPredictor(settings.MODEL_PATH, settings.MODEL_CONFIG_PATH)
