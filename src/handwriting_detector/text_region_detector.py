from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .config import TextRegionConfig


@dataclass
class TextRegion:
    top: int
    left: int
    bottom: int
    right: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


class BaseTextRegionDetector:
    def detect(self, image: np.ndarray) -> List[TextRegion]:
        raise NotImplementedError


class ProjectionTextRegionDetector(BaseTextRegionDetector):
    """Light-weight text region detector using projection profiles."""

    def __init__(
        self,
        min_row_coverage: float = 0.01,
        min_col_coverage: float = 0.005,
        min_height: int = 30,
        min_width: int = 30,
        threshold: int = 240,
    ) -> None:
        self.min_row_coverage = min_row_coverage
        self.min_col_coverage = min_col_coverage
        self.min_height = min_height
        self.min_width = min_width
        self.threshold = threshold

    def detect(self, image: np.ndarray) -> List[TextRegion]:
        if image.ndim == 3:
            image = image.mean(axis=2)
        image = image.astype(np.uint8)
        mask = image < self.threshold

        row_density = mask.mean(axis=1)
        row_mask = row_density >= self.min_row_coverage
        row_segments = self._mask_to_segments(row_mask)

        regions: List[TextRegion] = []
        for row_start, row_end in row_segments:
            sub_mask = mask[row_start:row_end]
            col_density = sub_mask.mean(axis=0)
            col_mask = col_density >= self.min_col_coverage
            col_segments = self._mask_to_segments(col_mask)
            for col_start, col_end in col_segments:
                height = row_end - row_start
                width = col_end - col_start
                if height < self.min_height or width < self.min_width:
                    continue
                regions.append(TextRegion(row_start, col_start, row_end, col_end))

        return regions

    @staticmethod
    def _mask_to_segments(mask: np.ndarray) -> List[tuple]:
        segments = []
        start = None
        for idx, val in enumerate(mask):
            if val and start is None:
                start = idx
            elif not val and start is not None:
                segments.append((start, idx))
                start = None
        if start is not None:
            segments.append((start, len(mask)))
        return segments


def build_text_region_detector(config: TextRegionConfig) -> Optional[BaseTextRegionDetector]:
    if not config.enabled:
        return None

    if config.model_name.lower() == "projection":
        return ProjectionTextRegionDetector()

    # Placeholder for future integration with CRAFT/DBNet
    if config.model_name.lower() in {"craft", "dbnet"}:
        raise NotImplementedError(
            f"{config.model_name} 检测器尚未内置，请在 build_text_region_detector 中实现或禁用 text_region"
        )

    return ProjectionTextRegionDetector()
