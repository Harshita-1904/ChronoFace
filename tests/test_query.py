import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TEST_IMAGES_DIR = os.path.join(os.path.dirname(__file__), "test_images")

FACE_0 = os.path.join(TEST_IMAGES_DIR, "face_0.jpg")
FACE_1 = os.path.join(TEST_IMAGES_DIR, "face_1.jpg")

has_test_images = os.path.exists(FACE_0) and os.path.exists(FACE_1)


@pytest.mark.skipif(not has_test_images, reason="Test images not available")
class TestQuery:
    def test_query_same_face_returns_exact_match(self, fresh_chroma_dir):
        from chronoface import enroll_image, query_image

        enroll_image(path=FACE_0, era="2010s", uploader_id="user_a")
        enroll_image(path=FACE_1, era="2000s", uploader_id="user_b")

        matches = query_image(path=FACE_0, top_k=5)

        assert len(matches) > 0
        exact = [m for m in matches if m.kinship == "Exact Match"]
        assert len(exact) >= 1

        match = exact[0]
        assert match.uploader_id == "user_a"
        assert match.era == "2010s"
        assert match.confidence > 0

    def test_query_different_face_no_exact_match(self, fresh_chroma_dir):
        from chronoface import enroll_image, query_image

        enroll_image(path=FACE_0, era="2010s", uploader_id="user_a")
        enroll_image(path=FACE_1, era="2000s", uploader_id="user_b")

        matches = query_image(path=FACE_1, top_k=5)

        face_0_matches = [m for m in matches if m.uploader_id == "user_a"]
        for m in face_0_matches:
            assert m.kinship != "Exact Match"

    def test_query_returns_match_objects(self, fresh_chroma_dir):
        from chronoface import enroll_image, query_image, Match

        enroll_image(path=FACE_0, era="2010s", uploader_id="user_a")

        matches = query_image(path=FACE_0, top_k=5)
        for m in matches:
            assert isinstance(m, Match)
            assert m.kinship in ("Exact Match", "Relative Match")
            assert 0 <= m.confidence <= 100
            assert m.vector_id
            assert m.era

    def test_query_to_dict(self, fresh_chroma_dir):
        from chronoface import enroll_image, query_image

        enroll_image(path=FACE_0, era="2010s", uploader_id="user_a")

        matches = query_image(path=FACE_0, top_k=5)
        if matches:
            d = matches[0].to_dict()
            assert "kinship" in d
            assert "confidence" in d
            assert "vector_id" in d
            assert "era" in d

    def test_query_custom_metadata_in_match(self, fresh_chroma_dir):
        from chronoface import enroll_image, query_image

        enroll_image(
            path=FACE_0,
            era="1940s",
            uploader_id="archive",
            metadata={
                "name": "James O'Connor",
                "birth_year": 1922,
            },
        )

        matches = query_image(path=FACE_0, top_k=5)
        assert len(matches) > 0

        match = matches[0]
        assert match.extra["name"] == "James O'Connor"
        assert match.extra["birth_year"] == 1922

        d = match.to_dict()
        assert d["name"] == "James O'Connor"
        assert d["birth_year"] == 1922
        assert "uploader_id" in d
        assert "extra" not in d
