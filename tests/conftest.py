import os
import sys
import shutil
import uuid
from io import BytesIO

import numpy as np
from PIL import Image

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_TEST_DIR = os.path.join(os.path.dirname(__file__), "test_chroma_data")


def reset_singletons():
    from chronoface.db import store as store_module
    from chronoface.core import extractor as extractor_module
    from chronoface.core import restorer as restorer_module
    from chronoface import config as config_module

    store_module._store = None
    extractor_module._extractor = None
    restorer_module._restorer = None
    config_module._config = None


@pytest.fixture
def fresh_chroma_dir():
    test_id = uuid.uuid4().hex[:8]
    chroma_dir = os.path.join(BASE_TEST_DIR, f"run_{test_id}")
    os.environ["CHRONOFACE_CHROMA_PATH"] = chroma_dir
    reset_singletons()
    yield chroma_dir
    reset_singletons()
    shutil.rmtree(chroma_dir, ignore_errors=True)


def create_test_image(
    width: int = 256,
    height: int = 256,
    mode: str = "RGB",
    blur: bool = False,
) -> bytes:
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode=mode)
    if blur:
        from PIL import ImageFilter

        img = img.filter(ImageFilter.GaussianBlur(radius=20))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def create_tiny_image() -> bytes:
    arr = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
    img = Image.fromarray(arr, "RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def valid_image_bytes() -> bytes:
    return create_test_image(256, 256)


@pytest.fixture
def tiny_image_bytes() -> bytes:
    return create_tiny_image()


@pytest.fixture
def blurry_image_bytes() -> bytes:
    return create_test_image(256, 256, blur=True)
