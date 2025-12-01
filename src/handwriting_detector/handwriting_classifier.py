from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from .config import ClassifierConfig


class HandwritingClassifier:
    """Binary classifier that determines whether patches contain handwriting."""

    def __init__(self, config: Optional[ClassifierConfig] = None):
        self.config = config or ClassifierConfig()
        self.device = torch.device(self.config.device)
        self.model = self._build_model(self.config.model_name)
        self.model.to(self.device)
        self.model.eval()

        if self.config.weights_path:
            self._load_weights(self.config.weights_path)

    def _build_model(self, model_name: str) -> nn.Module:
        if model_name == "mobilenet_v3_small":
            model = models.mobilenet_v3_small(weights=None)
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, 1)
        elif model_name == "efficientnet_b0":
            model = models.efficientnet_b0(weights=None)
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, 1)
        else:
            raise ValueError(f"Unsupported model name: {model_name}")
        return model

    def _load_weights(self, weights_path: Path) -> None:
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)

    def predict(self, patches: List[np.ndarray]) -> np.ndarray:
        """Predict handwriting probability for each patch."""
        if not patches:
            return np.array([])

        batch_size = self.config.batch_size
        predictions = []

        for i in range(0, len(patches), batch_size):
            batch = patches[i : i + batch_size]
            batch_tensor = self._prepare_batch(batch)
            with torch.no_grad():
                logits = self.model(batch_tensor)
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
                predictions.extend(probs)

        return np.array(predictions)

    def _prepare_batch(self, patches: List[np.ndarray]) -> torch.Tensor:
        batch = []
        for patch in patches:
            if patch.ndim == 2:
                patch = np.stack([patch] * 3, axis=-1)
            patch = patch.astype(np.float32) / 255.0
            patch = np.transpose(patch, (2, 0, 1))
            batch.append(patch)

        batch_tensor = torch.tensor(batch, dtype=torch.float32, device=self.device)
        batch_tensor = F.interpolate(batch_tensor, size=self.config.input_size, mode="bilinear", align_corners=False)

        return batch_tensor
