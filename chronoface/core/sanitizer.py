from __future__ import annotations

from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image

from chronoface.config import get_config
from chronoface.core.exceptions import (
    ImageTooBlurryError,
    ImageTooSmallError,
    InvalidImageError,
)


def sanitize_and_validate(
    raw_bytes: bytes, return_meta: bool = False
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    try:
        img = Image.open(BytesIO(raw_bytes))
    except Exception as e:
        raise InvalidImageError(f"Cannot decode image: {e}")

    original_mode = img.mode
    has_exif = "exif" in img.info or hasattr(img, "_getexif")

    clean_img = Image.new(img.mode, img.size)
    clean_img.putdata(list(img.getdata()))

    if clean_img.mode != "RGB":
        clean_img = clean_img.convert("RGB")

    img_array = np.array(clean_img)
    img_array = img_array[:, :, ::-1].copy()

    del img, clean_img

    config = get_config()
    h, w = img_array.shape[:2]
    if h < config.min_resolution or w < config.min_resolution:
        raise ImageTooSmallError(
            f"Image resolution is {w}x{h}, "
            f"minimum is {config.min_resolution}x{config.min_resolution}"
        )

    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < config.blur_threshold:
        raise ImageTooBlurryError(
            f"Image is too blurry (Laplacian variance={blur_score:.1f}, "
            f"threshold={config.blur_threshold})"
        )

    del gray

    if return_meta:
        meta = {
            "original_mode": original_mode,
            "resolution": (w, h),
            "blur_score": round(blur_score, 1),
            "exif_present": has_exif,
        }
        return img_array, meta

    return img_array
