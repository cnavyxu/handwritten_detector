from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class RendererConfig:
    """Configuration related to PDF rendering."""

    dpi: int = 150
    grayscale: bool = True
    use_cache: bool = False
    cache_dir: Optional[Path] = None


@dataclass
class PatcherConfig:
    """Configuration for the sliding window patch extraction step."""

    patch_size: Tuple[int, int] = (256, 256)
    stride: int = 128
    pad_to_window: bool = True
    pad_mode: str = "reflect"


@dataclass
class ClassifierConfig:
    """Configuration for the handwriting classifier."""

    model_name: str = "mobilenet_v3_small"
    threshold: float = 0.6
    batch_size: int = 64
    weights_path: Optional[Path] = None
    device: str = "cpu"
    input_size: Tuple[int, int] = (224, 224)
    num_workers: int = 0


@dataclass
class TextRegionConfig:
    """Optional configuration for text region detection (strategy B)."""

    enabled: bool = False
    model_name: str = "craft"
    weights_path: Optional[Path] = None


@dataclass
class DetectorConfig:
    """Top-level configuration container for the detector."""

    renderer: RendererConfig = field(default_factory=RendererConfig)
    patcher: PatcherConfig = field(default_factory=PatcherConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    text_region: TextRegionConfig = field(default_factory=TextRegionConfig)

    def copy(self) -> "DetectorConfig":
        return DetectorConfig(
            renderer=RendererConfig(**vars(self.renderer)),
            patcher=PatcherConfig(**vars(self.patcher)),
            classifier=ClassifierConfig(**vars(self.classifier)),
            text_region=TextRegionConfig(**vars(self.text_region)),
        )
