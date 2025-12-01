from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from .config import DetectorConfig
from .handwriting_classifier import HandwritingClassifier
from .image_patcher import ImagePatcher
from .pdf_renderer import PDFRenderer
from .text_region_detector import build_text_region_detector


@dataclass
class PageDetectionResult:
    """Result of handwriting detection for a single page."""

    page_number: int
    has_handwriting: bool
    confidence: float
    patch_probabilities: List[float]
    patch_coordinates: List[tuple]
    num_patches_detected: int


@dataclass
class PDFDetectionResult:
    """Result of handwriting detection for an entire PDF."""

    pdf_path: Path
    pages: List[PageDetectionResult]

    @property
    def has_handwriting(self) -> bool:
        return any(page.has_handwriting for page in self.pages)

    @property
    def num_pages_with_handwriting(self) -> int:
        return sum(1 for page in self.pages if page.has_handwriting)


class HandwritingDetector:
    """Main detector for finding handwritten content in PDF documents."""

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config or DetectorConfig()
        self.renderer = PDFRenderer(self.config.renderer)
        self.patcher = ImagePatcher(self.config.patcher)
        self.classifier = HandwritingClassifier(self.config.classifier)
        self.text_region_detector = build_text_region_detector(self.config.text_region)

    def detect_pdf(
        self, pdf_path: Union[str, Path], first_page: Optional[int] = None, last_page: Optional[int] = None
    ) -> PDFDetectionResult:
        """Detect handwriting in a PDF document.

        Args:
            pdf_path: Path to PDF file.
            first_page: First page to process (1-indexed).
            last_page: Last page to process (1-indexed).

        Returns:
            PDFDetectionResult containing detection results for all pages.
        """
        pdf_path = Path(pdf_path)
        page_images = self.renderer.render_pdf(pdf_path, first_page, last_page)

        page_results = []
        for page_idx, image in enumerate(page_images):
            page_number = (first_page or 1) + page_idx
            result = self.detect_page(image, page_number)
            page_results.append(result)

        return PDFDetectionResult(pdf_path=pdf_path, pages=page_results)

    def detect_page(self, image: np.ndarray, page_number: int = 1) -> PageDetectionResult:
        """Detect handwriting in a single page image.

        Args:
            image: Page image as numpy array.
            page_number: Page number for tracking.

        Returns:
            PageDetectionResult for this page.
        """
        patches: List[np.ndarray] = []
        coordinates = []

        if self.text_region_detector:
            regions = self.text_region_detector.detect(image)
            for region in regions:
                region_img = image[region.top : region.bottom, region.left : region.right]
                region_patches, region_coords = self.patcher.extract_patches(
                    region_img, offset=(region.top, region.left)
                )
                patches.extend(region_patches)
                coordinates.extend(region_coords)

        if not patches:
            patches, coordinates = self.patcher.extract_patches(image)

        probabilities = self.classifier.predict(patches)

        threshold = self.config.classifier.threshold
        detected_mask = probabilities >= threshold
        num_detected = int(detected_mask.sum())

        has_handwriting = num_detected > 0
        confidence = float(probabilities.max()) if len(probabilities) > 0 else 0.0

        return PageDetectionResult(
            page_number=page_number,
            has_handwriting=has_handwriting,
            confidence=confidence,
            patch_probabilities=probabilities.tolist(),
            patch_coordinates=coordinates,
            num_patches_detected=num_detected,
        )

    def visualize_detection(self, image: np.ndarray, result: PageDetectionResult):
        """Visualize detection results on the image.

        Args:
            image: Original page image.
            result: Detection result for the page.

        Returns:
            PIL Image with detected patches highlighted.
        """
        threshold = self.config.classifier.threshold
        detected_indices = [
            i for i, prob in enumerate(result.patch_probabilities) if prob >= threshold
        ]
        return self.patcher.visualize_patches(image, result.patch_coordinates, detected_indices)
