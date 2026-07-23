from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _get_env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _get_float_env(key: str, default: float) -> float:
    return float(os.environ.get(key, default))


def _get_int_env(key: str, default: int) -> int:
    return int(os.environ.get(key, default))


@dataclass
class Config:
    model_name: str = field(
        default_factory=lambda: _get_env("CHRONOFACE_MODEL_NAME", "buffalo_l")
    )
    model_version: str = field(
        default_factory=lambda: _get_env("CHRONOFACE_MODEL_VERSION", "arcface_r50_v1")
    )
    chroma_persist_dir: str = field(
        default_factory=lambda: _get_env(
            "CHRONOFACE_CHROMA_PATH",
            str(Path(__file__).resolve().parent.parent / "chroma_data"),
        )
    )
    chroma_collection: str = field(
        default_factory=lambda: _get_env("CHRONOFACE_CHROMA_COLLECTION", "face_vectors")
    )
    threshold_exact: float = field(
        default_factory=lambda: _get_float_env("CHRONOFACE_THRESHOLD_EXACT", 0.35)
    )
    threshold_relative: float = field(
        default_factory=lambda: _get_float_env("CHRONOFACE_THRESHOLD_RELATIVE", 0.55)
    )
    max_image_size_mb: int = field(
        default_factory=lambda: _get_int_env("CHRONOFACE_MAX_IMAGE_SIZE_MB", 10)
    )
    min_resolution: int = field(
        default_factory=lambda: _get_int_env("CHRONOFACE_MIN_RESOLUTION", 112)
    )
    blur_threshold: float = field(
        default_factory=lambda: _get_float_env("CHRONOFACE_BLUR_THRESHOLD", 100.0)
    )
    detection_size: tuple[int, int] = (640, 640)
    gfpgan_model_url: str = (
        "https://github.com/TencentARC/GFPGAN/releases/download/"
        "v1.3.0/GFPGANv1.3.pth"
    )
    gfpgan_arch: str = "clean"
    gfpgan_channel_multiplier: int = 2


_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config
