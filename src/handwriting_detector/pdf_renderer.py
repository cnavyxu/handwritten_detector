from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from pdf2image import convert_from_path

from .config import RendererConfig


class PDFRenderer:
    """Renders PDF pages to grayscale images at the specified DPI."""

    def __init__(self, config: Optional[RendererConfig] = None):
        self.config = config or RendererConfig()

    def render_pdf(
        self, pdf_path: Union[str, Path], first_page: Optional[int] = None, last_page: Optional[int] = None
    ) -> List[np.ndarray]:
        """Render PDF pages to grayscale images.

        Args:
            pdf_path: Path to the PDF file.
            first_page: First page to convert (1-indexed). If None, starts from page 1.
            last_page: Last page to convert (1-indexed). If None, converts until the last page.

        Returns:
            List of numpy arrays, one per page, in grayscale (H, W) format, dtype uint8.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        if self.config.use_cache and self.config.cache_dir:
            cached = self._load_from_cache(pdf_path, first_page, last_page)
            if cached is not None:
                return cached

        pil_images = convert_from_path(
            str(pdf_path), dpi=self.config.dpi, grayscale=self.config.grayscale, first_page=first_page, last_page=last_page
        )

        images = []
        for pil_img in pil_images:
            if self.config.grayscale and pil_img.mode != "L":
                pil_img = pil_img.convert("L")
            img_array = np.array(pil_img, dtype=np.uint8)
            images.append(img_array)

        if self.config.use_cache and self.config.cache_dir:
            self._save_to_cache(pdf_path, first_page, last_page, images)

        return images

    def _load_from_cache(
        self, pdf_path: Path, first_page: Optional[int], last_page: Optional[int]
    ) -> Optional[List[np.ndarray]]:
        cache_key = self._compute_cache_key(pdf_path, first_page, last_page)
        cache_file = self.config.cache_dir / f"{cache_key}.npz"
        if cache_file.exists():
            data = np.load(cache_file)
            return [data[key] for key in sorted(data.keys())]
        return None

    def _save_to_cache(
        self, pdf_path: Path, first_page: Optional[int], last_page: Optional[int], images: List[np.ndarray]
    ) -> None:
        cache_key = self._compute_cache_key(pdf_path, first_page, last_page)
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.config.cache_dir / f"{cache_key}.npz"
        np.savez_compressed(cache_file, **{f"page_{i}": img for i, img in enumerate(images)})

    def _compute_cache_key(self, pdf_path: Path, first_page: Optional[int], last_page: Optional[int]) -> str:
        key_str = f"{pdf_path.name}_{pdf_path.stat().st_mtime}_{self.config.dpi}_{first_page}_{last_page}"
        return hashlib.md5(key_str.encode()).hexdigest()
