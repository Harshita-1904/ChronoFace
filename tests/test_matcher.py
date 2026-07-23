import os
from chronoface.core.matcher import classify_distance, classify_matches, Match
from chronoface.config import get_config


class TestClassifyDistance:
    def test_exact_match_low_distance(self):
        config = get_config()
        kinship, conf = classify_distance(0.10)
        assert kinship == "Exact Match"
        assert conf > 0

    def test_exact_match_boundary(self):
        config = get_config()
        kinship, _ = classify_distance(config.threshold_exact - 0.01)
        assert kinship == "Exact Match"

    def test_relative_match_low_boundary(self):
        config = get_config()
        kinship, _ = classify_distance(config.threshold_exact + 0.01)
        assert kinship == "Relative Match"

    def test_relative_match_high_boundary(self):
        config = get_config()
        kinship, _ = classify_distance(config.threshold_relative)
        assert kinship == "Relative Match"

    def test_unknown_above_relative(self):
        config = get_config()
        kinship, _ = classify_distance(config.threshold_relative + 0.01)
        assert kinship == "Unknown"

    def test_confidence_capped_at_100(self):
        _, conf = classify_distance(0.0)
        assert conf == 100.0

    def test_confidence_floored_at_0(self):
        _, conf = classify_distance(2.0)
        assert conf == 0.0


class TestClassifyMatches:
    def test_empty_results(self):
        matches = classify_matches([])
        assert matches == []

    def test_unknown_results_filtered(self):
        config = get_config()
        results = [
            {
                "vector_id": "abc",
                "distance": config.threshold_relative + 0.1,
                "metadata": {"era": "1920s", "uploader_id": "user1",
                             "model_version": "v1", "created_at": "2024-01-01"},
            }
        ]
        matches = classify_matches(results)
        assert len(matches) == 0

    def test_exact_match_returned(self):
        results = [
            {
                "vector_id": "abc",
                "distance": 0.20,
                "metadata": {"era": "1920s", "uploader_id": "user1",
                             "model_version": "v1", "created_at": "2024-01-01"},
            }
        ]
        matches = classify_matches(results)
        assert len(matches) == 1
        assert matches[0].kinship == "Exact Match"
        assert matches[0].vector_id == "abc"
        assert matches[0].era == "1920s"

    def test_to_dict(self):
        results = [
            {
                "vector_id": "abc",
                "distance": 0.20,
                "metadata": {"era": "1920s", "uploader_id": "user1",
                             "model_version": "v1", "created_at": "2024-01-01"},
            }
        ]
        matches = classify_matches(results)
        d = matches[0].to_dict()
        assert d["kinship"] == "Exact Match"
        assert d["vector_id"] == "abc"
        assert d["era"] == "1920s"

    def test_extra_metadata_populated(self):
        results = [
            {
                "vector_id": "abc",
                "distance": 0.20,
                "metadata": {
                    "era": "1920s",
                    "uploader_id": "user1",
                    "model_version": "v1",
                    "created_at": "2024-01-01",
                    "name": "Jane Doe",
                    "birth_year": 1901,
                    "notes": "family photo",
                },
            }
        ]
        matches = classify_matches(results)
        assert len(matches) == 1
        m = matches[0]
        assert m.extra["name"] == "Jane Doe"
        assert m.extra["birth_year"] == 1901
        assert m.extra["notes"] == "family photo"
        assert "era" not in m.extra
        assert "uploader_id" not in m.extra
        assert "model_version" not in m.extra
        assert "created_at" not in m.extra

    def test_extra_in_to_dict(self):
        results = [
            {
                "vector_id": "abc",
                "distance": 0.20,
                "metadata": {
                    "era": "1920s",
                    "uploader_id": "user1",
                    "model_version": "v1",
                    "created_at": "2024-01-01",
                    "name": "Jane Doe",
                },
            }
        ]
        matches = classify_matches(results)
        d = matches[0].to_dict()
        assert d["name"] == "Jane Doe"
        assert d["era"] == "1920s"
        assert "extra" not in d

    def test_repr_with_extra(self):
        results = [
            {
                "vector_id": "abc",
                "distance": 0.20,
                "metadata": {
                    "era": "1920s",
                    "uploader_id": "user1",
                    "model_version": "v1",
                    "created_at": "2024-01-01",
                    "name": "Jane Doe",
                },
            }
        ]
        matches = classify_matches(results)
        repr_str = repr(matches[0])
        assert "Jane Doe" in repr_str
        assert "Match(" in repr_str
