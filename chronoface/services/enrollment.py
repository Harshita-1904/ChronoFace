from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Callable

from chronoface.config import get_config
from chronoface.core.extractor import get_extractor
from chronoface.core.ingestion import load_image
from chronoface.core.purger import secure_wipe
from chronoface.core.sanitizer import sanitize_and_validate
from chronoface.db.store import get_store

_RESERVED_KEYS = {"uploader_id", "era", "model_version", "created_at"}
_ALLOWED_VALUE_TYPES = (str, int, float, bool)


def _validate_custom_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    for key, value in metadata.items():
        if key in _RESERVED_KEYS:
            raise ValueError(
                f"Metadata key '{key}' is reserved and cannot be set "
                f"via the metadata parameter. Use the dedicated parameter instead."
            )
        if isinstance(value, bool) or isinstance(value, (str, int, float)):
            continue
        raise ValueError(
            f"Metadata value for key '{key}' must be str, int, float, or bool, "
            f"got {type(value).__name__}"
        )
    return metadata


def enroll_image(
    path: str,
    era: str = "modern",
    is_historical: bool = False,
    uploader_id: str = "local_user",
    metadata: dict[str, Any] | None = None,
    on_step: Callable[[str, dict], None] | None = None,
) -> str:
    config = get_config()

    raw_bytes = load_image(path)

    if on_step:
        on_step("load", {"path": path, "file_size": os.path.getsize(path)})

    if on_step:
        image, san_meta = sanitize_and_validate(raw_bytes, return_meta=True)
        on_step("sanitize", san_meta)
    else:
        image = sanitize_and_validate(raw_bytes)

    if is_historical:
        from chronoface.core.restorer import get_restorer

        restored_image = get_restorer().restore(image)
        secure_wipe(image)
        image = restored_image
        restored_image = None

        if on_step:
            on_step("restore", {"restored": True})

    if on_step:
        vector, det_meta = get_extractor().detect_and_embed(image, return_meta=True)
        on_step("detect", det_meta)
    else:
        vector = get_extractor().detect_and_embed(image)

    secure_wipe(raw_bytes, image)

    stored_metadata: dict[str, Any] = {
        "uploader_id": uploader_id,
        "era": era,
        "model_version": config.model_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    if metadata:
        _validate_custom_metadata(metadata)
        stored_metadata.update(metadata)

    vector_id = get_store().insert(vector, stored_metadata)

    if on_step:
        on_step("store", {"vector_id": vector_id, "metadata": stored_metadata})

    secure_wipe(vector)

    return vector_id
