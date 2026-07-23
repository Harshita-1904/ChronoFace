from __future__ import annotations

import os

from chronoface.config import get_config
from chronoface.core.exceptions import ImageNotFoundError, ImageTooLargeError


def load_image(path: str) -> bytes:
    if not os.path.isfile(path):
        raise ImageNotFoundError(f"File not found: {path}")

    file_size = os.path.getsize(path)
    max_bytes = get_config().max_image_size_mb * 1024 * 1024
    if file_size > max_bytes:
        raise ImageTooLargeError(
            f"Image is {file_size / 1024 / 1024:.1f}MB, "
            f"max allowed is {get_config().max_image_size_mb}MB"
        )

    with open(path, "rb") as f:
        raw_bytes = f.read()

    return raw_bytes
