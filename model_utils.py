from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
MAPPING_PATH = BASE_DIR / "gtsrb_class_mapping.json"
NUM_CLASSES = 43
IMG_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

with MAPPING_PATH.open("r", encoding="utf-8") as file:
    _mapping = json.load(file)
CLASS_NAMES = [_mapping[str(i)] for i in range(NUM_CLASSES)]

# Must match the notebook's eval_transform exactly.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CustomCNN(nn.Module):
    """Architecture copied from the supplied training notebook."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(512, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.4), nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(model_name: str) -> nn.Module:
    if model_name == "CustomCNN":
        return CustomCNN(NUM_CLASSES)
    if model_name == "ResNet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        return model
    if model_name == "GoogLeNet":
        # The notebook disabled GoogLeNet's auxiliary heads before training.
        model = models.googlenet(weights=None, aux_logits=False, init_weights=False)
        model.aux_logits = False
        model.aux1 = None
        model.aux2 = None
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        return model
    raise ValueError(f"Unknown model: {model_name}")


def load_checkpoint(model_name: str, model_dir: Path, device: torch.device) -> nn.Module:
    checkpoint_path = model_dir / f"{model_name}_best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model file not found: {checkpoint_path}")

    model = build_model(model_name)
    state_dict: Any = torch.load(checkpoint_path, map_location=device, weights_only=True)
    # Strict loading is intentional: it catches architecture/checkpoint mismatches.
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def predict_image(model: nn.Module, image: Image.Image, device: torch.device, top_k: int = 3):
    image = image.convert("RGB")
    tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        values, indices = torch.topk(probabilities, k=min(top_k, NUM_CLASSES))

    results = []
    for probability, class_id in zip(values.cpu().tolist(), indices.cpu().tolist()):
        results.append({
            "class_id": int(class_id),
            "class_name": CLASS_NAMES[int(class_id)],
            "confidence": float(probability),
        })
    return results
