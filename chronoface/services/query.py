from __future__ import annotations

import os
from typing import Callable

from chronoface.core.extractor import get_extractor
from chronoface.core.ingestion import load_image
from chronoface.core.matcher import Match, classify_matches
from chronoface.core.purger import secure_wipe
from chronoface.core.sanitizer import sanitize_and_validate
from chronoface.db.store import get_store


def query_image(
    path: str,
    top_k: int = 10,
    on_step: Callable[[str, dict], None] | None = None,
) -> list[Match]:
    raw_bytes = load_image(path)

    if on_step:
        on_step("load", {"path": path, "file_size": os.path.getsize(path)})

    if on_step:
        image, san_meta = sanitize_and_validate(raw_bytes, return_meta=True)
        on_step("sanitize", san_meta)
    else:
        image = sanitize_and_validate(raw_bytes)

    if on_step:
        vector, det_meta = get_extractor().detect_and_embed(image, return_meta=True)
        on_step("detect", det_meta)
    else:
        vector = get_extractor().detect_and_embed(image)

    secure_wipe(raw_bytes, image)

    store = get_store()
    raw_results = store.search(vector, top_k=top_k)

    if on_step:
        on_step("search", {
            "top_k": top_k,
            "db_size": store.count(),
            "raw_results": raw_results,
        })

    secure_wipe(vector)

    matches = classify_matches(raw_results)

    if on_step:
        on_step("classify", {"matches": [m.to_dict() for m in matches]})

    return matches
