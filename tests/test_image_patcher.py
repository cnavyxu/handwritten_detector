import numpy as np

from handwriting_detector.config import PatcherConfig
from handwriting_detector.image_patcher import ImagePatcher


def test_patcher_extracts_correct_number_of_patches():
    image = np.random.randint(0, 255, size=(512, 512), dtype=np.uint8)
    config = PatcherConfig(patch_size=(256, 256), stride=128)
    patcher = ImagePatcher(config)

    patches, coords = patcher.extract_patches(image)

    assert len(patches) == len(coords)
    assert len(patches) == 16


def test_patcher_padding_behavior():
    image = np.random.randint(0, 255, size=(300, 300), dtype=np.uint8)
    config = PatcherConfig(patch_size=(256, 256), stride=200, pad_to_window=True)
    patcher = ImagePatcher(config)

    patches, coords = patcher.extract_patches(image)

    for patch in patches:
        assert patch.shape == (256, 256)

    assert len(coords) == len(patches)


def test_patcher_offset_coordinates():
    image = np.random.randint(0, 255, size=(128, 128), dtype=np.uint8)
    config = PatcherConfig(patch_size=(64, 64), stride=64, pad_to_window=False)
    patcher = ImagePatcher(config)

    patches, coords = patcher.extract_patches(image, offset=(10, 20))

    assert coords[0] == (10, 20)
    assert coords[1] == (10, 84)
    assert coords[2] == (74, 20)
    assert coords[3] == (74, 84)
