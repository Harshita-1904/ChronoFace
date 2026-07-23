import os
import sys
from io import BytesIO
from PIL import Image
import numpy as np

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TEST_CHROMA_DIR = os.path.join(os.path.dirname(__file__), "test_chroma_data")
os.environ["CHRONOFACE_CHROMA_PATH"] = TEST_CHROMA_DIR

from chronoface.core.ingestion import load_image
from chronoface.core.exceptions import ImageNotFoundError, ImageTooLargeError


class TestLoadImage:
    def test_load_valid_file(self, tmp_path):
        arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        path = tmp_path / "test.jpg"
        img.save(str(path), format="JPEG")

        raw = load_image(str(path))
        assert isinstance(raw, bytes)
        assert len(raw) > 0

    def test_file_not_found(self):
        with pytest.raises(ImageNotFoundError):
            load_image("/nonexistent/path/to/file.jpg")

    def test_file_too_large(self, tmp_path):
        large_path = tmp_path / "large.jpg"
        with open(large_path, "wb") as f:
            f.write(b"\x00" * (11 * 1024 * 1024))

        with pytest.raises(ImageTooLargeError):
            load_image(str(large_path))
