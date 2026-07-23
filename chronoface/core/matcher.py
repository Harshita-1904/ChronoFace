from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from chronoface.config import get_config

_RESERVED_METADATA_KEYS = {"uploader_id", "era", "model_version", "created_at"}


@dataclass
class Match:
    vector_id: str
    kinship: str
    confidence: float
    distance: float
    era: str
    uploader_id: str
    model_version: str
    created_at: str
    extra: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        base = (
            f"Match(kinship={self.kinship!r}, confidence={self.confidence:.1f}%, "
            f"era={self.era!r}, uploader_id={self.uploader_id!r})"
        )
        if self.extra:
            parts = ", ".join(f"{k}={v!r}" for k, v in self.extra.items())
            return f"{base[:-1]}, {parts})"
        return base

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "vector_id": self.vector_id,
            "kinship": self.kinship,
            "confidence": self.confidence,
            "distance": self.distance,
            "era": self.era,
            "uploader_id": self.uploader_id,
            "model_version": self.model_version,
            "created_at": self.created_at,
        }
        d.update(self.extra)
        return d


def classify_distance(distance: float) -> tuple[str, float]:
    config = get_config()
    confidence = max(0.0, min(100.0, (1.0 - distance) * 100.0))

    if distance < config.threshold_exact:
        return ("Exact Match", confidence)
    elif distance <= config.threshold_relative:
        return ("Relative Match", confidence)
    else:
        return ("Unknown", confidence)


def classify_matches(results: list[dict]) -> list[Match]:
    matches: list[Match] = []
    for result in results:
        dist = result["distance"]
        meta = result["metadata"]
        kinship, confidence = classify_distance(dist)

        if kinship == "Unknown":
            continue

        extra = {
            k: v for k, v in meta.items() if k not in _RESERVED_METADATA_KEYS
        }

        matches.append(
            Match(
                vector_id=result["vector_id"],
                kinship=kinship,
                confidence=round(confidence, 1),
                distance=round(dist, 4),
                era=meta.get("era", ""),
                uploader_id=meta.get("uploader_id", ""),
                model_version=meta.get("model_version", ""),
                created_at=meta.get("created_at", ""),
                extra=extra,
            )
        )
    return matches
