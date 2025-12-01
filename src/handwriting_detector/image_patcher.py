from __future__ import annotations

from typing import List, Tuple

import numpy as np
from PIL import Image

from .config import PatcherConfig


class ImagePatcher:
    """Extracts patches from images using a sliding window approach."""

    def __init__(self, config: PatcherConfig = None):
        self.config = config or PatcherConfig()

    def extract_patches(
        self, image: np.ndarray, offset: Tuple[int, int] = (0, 0)
    ) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
        """Extract patches from an image using sliding window.

        Args:
            image: Input image as numpy array (H, W) or (H, W, C).
            offset: (row, col) offset that will be added to each patch coordinate. Useful when
                extracting patches from cropped regions of the original page.

        Returns:
            A tuple of:
                - List of patch arrays
                - List of (row, col) coordinates for each patch top-left corner (with offset applied)
        """
        if image.ndim == 2:
            h, w = image.shape
        else:
            h, w = image.shape[:2]

        patch_h, patch_w = self.config.patch_size
        stride = self.config.stride

        patches = []
        coordinates = []
        offset_r, offset_c = offset

        for r in range(0, h, stride):
            for c in range(0, w, stride):
                r_end = min(r + patch_h, h)
                c_end = min(c + patch_w, w)

                patch = image[r:r_end, c:c_end]

                if self.config.pad_to_window and (patch.shape[0] < patch_h or patch.shape[1] < patch_w):
                    patch = self._pad_patch(patch, patch_h, patch_w)

                patches.append(patch)
                coordinates.append((r + offset_r, c + offset_c))

        return patches, coordinates

    def _pad_patch(self, patch: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """Pad a patch to the target size.

        Args:
            patch: Input patch array.
            target_h: Target height.
            target_w: Target width.

        Returns:
            Padded patch.
        """
        if patch.ndim == 2:
            pad_h = target_h - patch.shape[0]
            pad_w = target_w - patch.shape[1]
            padding = ((0, pad_h), (0, pad_w))
        else:
            pad_h = target_h - patch.shape[0]
            pad_w = target_w - patch.shape[1]
            padding = ((0, pad_h), (0, pad_w), (0, 0))

        return np.pad(patch, padding, mode=self.config.pad_mode)

    def visualize_patches(
        self, image: np.ndarray, coordinates: List[Tuple[int, int]], detected_indices: List[int] = None
    ) -> Image.Image:
        """Visualize patch locations on the image.

        Args:
            image: Original image.
            coordinates: List of patch coordinates.
            detected_indices: Indices of patches that were detected as containing handwriting.

        Returns:
            PIL Image with patch boundaries drawn.
        """
        from PIL import ImageDraw

        if image.ndim == 2:
            vis_image = Image.fromarray(image).convert("RGB")
        else:
            vis_image = Image.fromarray(image)

        draw = ImageDraw.Draw(vis_image)
        patch_h, patch_w = self.config.patch_size

        detected_set = set(detected_indices or [])

        for i, (r, c) in enumerate(coordinates):
            color = "red" if i in detected_set else "green"
            draw.rectangle([c, r, c + patch_w, r + patch_h], outline=color, width=2)

        return vis_image
