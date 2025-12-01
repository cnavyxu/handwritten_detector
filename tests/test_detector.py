from pathlib import Path

import numpy as np

from handwriting_detector import DetectorConfig, HandwritingDetector


class DummyRenderer:
    def __init__(self):
        self.rendered = False

    def render_pdf(self, pdf_path, first_page=None, last_page=None):
        self.rendered = True
        page1 = np.zeros((256, 256), dtype=np.uint8)
        page2 = np.zeros((256, 256), dtype=np.uint8)
        return [page1, page2]


class DummyClassifier:
    def __init__(self, threshold=0.6):
        self.threshold = threshold

    def predict(self, patches):
        # First page: second patch exceeds threshold
        if len(patches) == 4:
            return np.array([0.1, self.threshold + 0.1, 0.2, 0.3])
        # Second page: no patches exceed threshold
        return np.array([0.1, 0.2, 0.3, 0.4])


def test_detector_combines_page_results(tmp_path):
    pdf_path = tmp_path / "dummy.pdf"
    pdf_path.write_text("dummy")

    config = DetectorConfig()
    config.patcher.patch_size = (128, 128)
    config.patcher.stride = 128
    config.classifier.threshold = 0.5

    detector = HandwritingDetector(config)
    detector.renderer = DummyRenderer()
    detector.classifier = DummyClassifier(config.classifier.threshold)

    result = detector.detect_pdf(pdf_path)

    assert result.has_handwriting is True
    assert result.num_pages_with_handwriting == 1
    assert result.pages[0].has_handwriting is True
    assert result.pages[1].has_handwriting is False
