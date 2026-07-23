import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TEST_IMAGES_DIR = os.path.join(os.path.dirname(__file__), "test_images")

FACE_0 = os.path.join(TEST_IMAGES_DIR, "face_0.jpg")
FACE_1 = os.path.join(TEST_IMAGES_DIR, "face_1.jpg")

has_test_images = os.path.exists(FACE_0) and os.path.exists(FACE_1)


@pytest.mark.skipif(not has_test_images, reason="Test images not available")
class TestEnrollment:
    def test_enroll_returns_vector_id(self, fresh_chroma_dir):
        from chronoface import enroll_image

        vector_id = enroll_image(
            path=FACE_0,
            era="2010s",
            is_historical=False,
            uploader_id="test_user",
        )
        assert isinstance(vector_id, str)
        assert len(vector_id) > 0

    def test_enroll_stores_in_chromadb(self, fresh_chroma_dir):
        from chronoface import enroll_image
        from chronoface.db.store import get_store

        vector_id = enroll_image(
            path=FACE_1,
            era="2000s",
            is_historical=False,
            uploader_id="test_user_2",
        )

        store = get_store()
        assert store.count() >= 1

        record = store.get_by_id(vector_id)
        assert record is not None
        assert record["metadata"]["era"] == "2000s"
        assert record["metadata"]["uploader_id"] == "test_user_2"
        assert record["metadata"]["model_version"] == "arcface_r50_v1"

    def test_enroll_custom_metadata_stored(self, fresh_chroma_dir):
        from chronoface import enroll_image
        from chronoface.db.store import get_store

        vector_id = enroll_image(
            path=FACE_0,
            era="1940s",
            uploader_id="archive",
            metadata={
                "name": "James O'Connor",
                "birth_year": 1922,
                "location": "Boston, MA",
            },
        )

        record = get_store().get_by_id(vector_id)
        assert record is not None
        assert record["metadata"]["name"] == "James O'Connor"
        assert record["metadata"]["birth_year"] == 1922
        assert record["metadata"]["location"] == "Boston, MA"
        assert record["metadata"]["era"] == "1940s"
        assert record["metadata"]["uploader_id"] == "archive"

    def test_enroll_reserved_key_rejected(self, fresh_chroma_dir):
        from chronoface import enroll_image

        with pytest.raises(ValueError, match="reserved"):
            enroll_image(
                path=FACE_0,
                metadata={"era": "hack"},
            )

    def test_enroll_invalid_metadata_type_rejected(self, fresh_chroma_dir):
        from chronoface import enroll_image

        with pytest.raises(ValueError, match="must be str, int, float, or bool"):
            enroll_image(
                path=FACE_0,
                metadata={"tags": ["a", "b"]},
            )

    def test_enroll_no_face_raises(self, fresh_chroma_dir):
        from chronoface import enroll_image
        from chronoface.core.exceptions import (
            NoFaceDetectedError,
            ImageTooBlurryError,
        )

        from PIL import Image
        import numpy as np
        from io import BytesIO

        arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        buf = BytesIO()
        img.save(buf, format="JPEG")
        no_face_path = os.path.join(TEST_IMAGES_DIR, "no_face.jpg")
        with open(no_face_path, "wb") as f:
            f.write(buf.getvalue())

        with pytest.raises((NoFaceDetectedError, ImageTooBlurryError)):
            enroll_image(path=no_face_path, era="2010s")

        if os.path.exists(no_face_path):
            os.remove(no_face_path)
