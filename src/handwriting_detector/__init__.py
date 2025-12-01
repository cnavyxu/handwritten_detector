from .config import (
    ClassifierConfig,
    DetectorConfig,
    PatcherConfig,
    RendererConfig,
    TextRegionConfig,
)
from .detector import HandwritingDetector, PageDetectionResult, PDFDetectionResult

__version__ = "1.0.0"
__all__ = [
    "HandwritingDetector",
    "DetectorConfig",
    "RendererConfig",
    "PatcherConfig",
    "ClassifierConfig",
    "TextRegionConfig",
    "PageDetectionResult",
    "PDFDetectionResult",
]
