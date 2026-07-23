#!/usr/bin/env python3
"""Manual test of ChronoFace on FG-NET Subject 003 using the public API.

Enrolls 3 photos (ages 20, 38, 61), then queries with a 4th photo (age 49).
Uses the on_step trace callback to print every intermediate pipeline stage.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

os.environ.setdefault("CHRONOFACE_CHROMA_PATH", str(PROJECT_ROOT / "chroma_data_manual"))
os.environ.setdefault("CHRONOFACE_BLUR_THRESHOLD", "5.0")

sys.path.insert(0, str(PROJECT_ROOT))

from chronoface import enroll_image, query_image
from chronoface.config import get_config

FGNET_DIR = PROJECT_ROOT / "archive" / "FGNET" / "images"

PHOTOS = [
    ("003A20.JPG", 20, "young_adult"),
    ("003A38.JPG", 38, "adult"),
    ("003A61.JPG", 61, "senior"),
]
QUERY_FILE = "003A49.JPG"
QUERY_AGE = 49

LINE = "=" * 70
THIN = "-" * 70


def make_tracer(label: str):
    t0 = [time.time()]

    def on_step(step: str, data: dict) -> None:
        elapsed = time.time() - t0[0]
        t0[0] = time.time()

        if step == "load":
            size = data["file_size"]
            size_str = f"{size / 1024:.1f}KB" if size >= 1024 else f"{size}B"
            print(f"  [{label}] load      {Path(data['path']).name}  ({size_str}, {elapsed:.3f}s)")

        elif step == "sanitize":
            w, h = data["resolution"]
            print(f"  [{label}] sanitize mode={data['original_mode']}→RGB  "
                  f"res={w}x{h}  blur={data['blur_score']:.1f}  "
                  f"exif={'stripped' if data['exif_present'] else 'none'}  ({elapsed:.3f}s)")

        elif step == "restore":
            print(f"  [{label}] restore   GFPGAN restoration applied  ({elapsed:.3f}s)")

        elif step == "detect":
            bbox = data.get("selected_bbox")
            bbox_str = f"  bbox={[int(v) for v in bbox]}" if bbox else ""
            age = data.get("detected_age", "?")
            gender = data.get("detected_gender", "?")
            print(f"  [{label}] detect    faces={data['faces_found']}  "
                  f"age={age}  gender={gender}{bbox_str}  ({elapsed:.3f}s)")
            print(f"  [{label}] embed     shape={data['embedding_shape']}  "
                  f"L2={data['l2_norm']:.4f}")

        elif step == "store":
            print(f"  [{label}] store     id={data['vector_id'][:16]}...  "
                  f"era={data['metadata'].get('era', '?')}  ({elapsed:.3f}s)")

        elif step == "search":
            results = data["raw_results"]
            print(f"  [{label}] search    top_k={data['top_k']}  db={data['db_size']}  "
                  f"returned={len(results)}  ({elapsed:.3f}s)")
            for i, r in enumerate(results):
                dist = r["distance"]
                era = r["metadata"].get("era", "?")
                print(f"           #{i + 1}  dist={dist:.4f}  era={era}  id={r['vector_id'][:16]}...")

        elif step == "classify":
            matches = data["matches"]
            print(f"  [{label}] classify  {len(matches)} match(es) passed threshold  ({elapsed:.3f}s)")
            for m in matches:
                print(f"           → {m['kinship']}  conf={m['confidence']:.1f}%  "
                      f"dist={m['distance']:.4f}  era={m['era']}")

    return on_step


def main() -> None:
    print(LINE)
    print("  ChronoFace Manual Test — Subject 003 (public API + on_step callback)")
    print(LINE)
    print(f"  Dataset:       {FGNET_DIR}")
    print(f"  ChromaDB:      {os.environ['CHRONOFACE_CHROMA_PATH']}")
    print(f"  Blur threshold: {os.environ.get('CHRONOFACE_BLUR_THRESHOLD', '100.0 (default)')}")
    cfg = get_config()
    print(f"  Kinship:       exact<{cfg.threshold_exact}, relative<{cfg.threshold_relative}")
    print(f"  Model:         {cfg.model_name} ({cfg.model_version})")

    chroma_path = os.environ["CHRONOFACE_CHROMA_PATH"]
    shutil.rmtree(chroma_path, ignore_errors=True)
    print(f"  Database wiped: {chroma_path}")

    enrolled_ids: list[str] = []

    for i, (filename, age, era) in enumerate(PHOTOS):
        print(f"\n{THIN}")
        print(f"  ENROLL {i + 1}/{len(PHOTOS)}: {filename}  (age {age}, era='{era}')")
        print(THIN)
        fpath = str(FGNET_DIR / filename)
        vid = enroll_image(
            fpath,
            era=era,
            is_historical=False,
            uploader_id="subject_003",
            on_step=make_tracer("enroll"),
        )
        enrolled_ids.append(vid)
        print(f"  ✓ vector_id={vid}")

    print(f"\n{THIN}")
    print(f"  Enrollment complete: {len(enrolled_ids)} vectors enrolled")
    print(THIN)

    print(f"\n{THIN}")
    print(f"  QUERY: {QUERY_FILE}  (age {QUERY_AGE})")
    print(THIN)
    matches = query_image(
        str(FGNET_DIR / QUERY_FILE),
        top_k=len(enrolled_ids),
        on_step=make_tracer("query"),
    )

    print(f"\n{LINE}")
    print(f"  Results: {len(matches)} match(es)")
    for m in matches:
        print(f"    {m}")
    if not matches:
        print(f"    (none — all distances exceeded relative threshold {cfg.threshold_relative})")
    print(LINE)


if __name__ == "__main__":
    main()
