from __future__ import annotations

from typing import Any

import numpy as np
from insightface.app import FaceAnalysis

from chronoface.config import get_config
from chronoface.core.exceptions import NoFaceDetectedError

_extractor: Extractor | None = None


class Extractor:
    def __init__(self) -> None:
        config = get_config()
        self._app = FaceAnalysis(name=config.model_name)
        self._app.prepare(ctx_id=-1, det_size=config.detection_size)

    def detect_and_embed(
        self, image: np.ndarray, return_meta: bool = False
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        faces = self._app.get(image)

        if not faces:
            raise NoFaceDetectedError("No face detected in the image")

        best_face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )

        embedding = best_face.normed_embedding
        norm = float(np.linalg.norm(embedding))
        if norm > 0:
            embedding = embedding / norm

        result = embedding.astype(np.float32)

        if return_meta:
            bbox = [float(v) for v in best_face.bbox]
            meta = {
                "faces_found": len(faces),
                "selected_bbox": bbox,
                "detected_age": int(best_face.age) if hasattr(best_face, "age") else None,
                "detected_gender": int(best_face.gender) if hasattr(best_face, "gender") else None,
                "embedding_shape": tuple(result.shape),
                "l2_norm": round(norm, 4),
            }
            return result, meta

        return result


def get_extractor() -> Extractor:
    global _extractor
    if _extractor is None:
        _extractor = Extractor()
    return _extractor
