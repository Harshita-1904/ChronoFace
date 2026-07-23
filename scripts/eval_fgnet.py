#!/usr/bin/env python3
"""FG-NET evaluation script for ChronoFace.

Tests 4 aspects:
1. Bulk enrollment of ~1002 images (face detection + embedding at scale)
2. Self-match sanity (query image -> top-1 should be itself)
3. Age-invariant recognition (query young photo -> find old photo of same person)
4. False positive analysis at current kinship thresholds

Usage:
    python scripts/eval_fgnet.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

os.environ.setdefault(
    "CHRONOFACE_CHROMA_PATH", str(PROJECT_ROOT / "chroma_data_fgnet")
)
os.environ.setdefault("CHRONOFACE_BLUR_THRESHOLD", "5.0")

sys.path.insert(0, str(PROJECT_ROOT))

from chronoface.config import get_config
from chronoface.core.exceptions import ChronoFaceError
from chronoface.core.extractor import get_extractor
from chronoface.core.ingestion import load_image
from chronoface.core.purger import secure_wipe
from chronoface.core.sanitizer import sanitize_and_validate
from chronoface.db.store import get_store
from chronoface.services.enrollment import enroll_image

FGNET_DIR = PROJECT_ROOT / "archive" / "FGNET" / "images"
RESULTS_FILE = PROJECT_ROOT / "fgnet_results.json"
TOP_K = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_filename(filename: str) -> tuple[str | None, int | None]:
    m = re.match(r"(\d{3})A(\d{2})", filename)
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def subject_from_metadata(meta: dict) -> str | None:
    uid = meta.get("uploader_id", "")
    if uid.startswith("subject_"):
        return uid[len("subject_"):]
    return None


def age_from_metadata(meta: dict) -> int | None:
    era = meta.get("era", "")
    if era.startswith("age_"):
        try:
            return int(era[len("age_"):])
        except ValueError:
            return None
    return None


def process_and_search(path: str, top_k: int = TOP_K) -> list[dict] | None:
    """Load, sanitize, extract, and search. Returns raw results or None on failure."""
    try:
        raw_bytes = load_image(path)
        image = sanitize_and_validate(raw_bytes)
        vector = get_extractor().detect_and_embed(image)
        secure_wipe(raw_bytes, image)
        results = get_store().search(vector, top_k=top_k)
        secure_wipe(vector)
        return results
    except ChronoFaceError:
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Phase 1: Bulk Enrollment
# ---------------------------------------------------------------------------

def phase1_enrollment() -> tuple[list, list, float]:
    print("\n" + "=" * 60)
    print("PHASE 1: Bulk Enrollment")
    print("=" * 60)

    files = sorted(FGNET_DIR.glob("*.JPG"))
    print(f"Found {len(files)} images")

    enrolled: list[tuple[str, str, int, str]] = []  # (filename, subject, age, vector_id)
    failures: list[dict] = []
    t0 = time.time()

    for i, fpath in enumerate(files):
        subject_id, age = parse_filename(fpath.name)
        if subject_id is None:
            continue

        try:
            vector_id = enroll_image(
                str(fpath),
                era=f"age_{age:02d}",
                is_historical=False,
                uploader_id=f"subject_{subject_id}",
            )
            enrolled.append((fpath.name, subject_id, age, vector_id))
        except ChronoFaceError as e:
            failures.append(
                {"file": fpath.name, "error": type(e).__name__, "detail": str(e)}
            )
        except Exception as e:
            failures.append(
                {"file": fpath.name, "error": type(e).__name__, "detail": str(e)}
            )

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(files) - i - 1) / rate
            print(
                f"  [{i+1}/{len(files)}] "
                f"Enrolled={len(enrolled)} Failed={len(failures)} "
                f"{elapsed:.1f}s elapsed, ETA {eta:.0f}s"
            )

    elapsed = time.time() - t0
    print(f"\n  Done in {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"  Enrolled: {len(enrolled)} / {len(files)}")
    print(f"  Failed:   {len(failures)}")

    if failures:
        by_error: dict[str, int] = defaultdict(int)
        for f in failures:
            by_error[f["error"]] += 1
        print("  Failure breakdown:")
        for err, count in sorted(by_error.items(), key=lambda x: -x[1]):
            print(f"    {err}: {count}")

    return enrolled, failures, elapsed


# ---------------------------------------------------------------------------
# Phase 2: Self-Match Sanity Check
# ---------------------------------------------------------------------------

def phase2_self_match(enrolled: list) -> dict:
    print("\n" + "=" * 60)
    print("PHASE 2: Self-Match Sanity Check")
    print("=" * 60)

    t0 = time.time()
    self_matches = 0
    tested = 0
    query_failures = 0
    mismatches: list[dict] = []

    for i, (filename, subject_id, age, vector_id) in enumerate(enrolled):
        fpath = FGNET_DIR / filename
        results = process_and_search(str(fpath), top_k=5)

        if results is None:
            query_failures += 1
            continue

        tested += 1
        if results[0]["vector_id"] == vector_id:
            self_matches += 1
        else:
            self_rank = None
            for idx, r in enumerate(results):
                if r["vector_id"] == vector_id:
                    self_rank = idx + 1
                    break
            mismatches.append(
                {
                    "file": filename,
                    "expected_id": vector_id,
                    "top1_id": results[0]["vector_id"],
                    "top1_distance": round(results[0]["distance"], 4),
                    "self_rank": self_rank,
                }
            )

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(enrolled) - i - 1) / rate
            print(
                f"  [{i+1}/{len(enrolled)}] "
                f"Self-match: {self_matches}/{tested} "
                f"({self_matches / tested * 100:.1f}%) "
                f"{elapsed:.1f}s, ETA {eta:.0f}s"
            )

    elapsed = time.time() - t0
    rate = self_matches / tested * 100 if tested > 0 else 0
    print(f"\n  Done in {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"  Tested:         {tested}")
    print(f"  Query failures: {query_failures}")
    print(f"  Self-matches:   {self_matches} ({rate:.1f}%)")
    if mismatches:
        print(f"  Mismatches:     {len(mismatches)}")
        for m in mismatches[:5]:
            print(f"    {m['file']}: top1_dist={m['top1_distance']}, self_rank={m['self_rank']}")

    return {
        "tested": tested,
        "query_failures": query_failures,
        "self_matches": self_matches,
        "self_match_rate": round(rate, 1),
        "mismatches": mismatches,
        "time_seconds": round(elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Phase 3: Age Cross-Matching
# ---------------------------------------------------------------------------

def phase3_age_cross_matching(enrolled: list) -> dict:
    print("\n" + "=" * 60)
    print("PHASE 3: Age Cross-Matching (age-invariant recognition)")
    print("=" * 60)

    by_subject: dict[str, list] = defaultdict(list)
    for filename, subject_id, age, vector_id in enrolled:
        by_subject[subject_id].append((age, filename, vector_id))

    pairs: list[tuple] = []
    for subject_id, photos in by_subject.items():
        photos.sort(key=lambda x: x[0])
        if len(photos) < 2:
            continue
        youngest = photos[0]
        oldest = photos[-1]
        age_gap = oldest[0] - youngest[0]
        if age_gap == 0:
            continue
        pairs.append(("young_to_old", subject_id, youngest, oldest, age_gap))
        pairs.append(("old_to_young", subject_id, oldest, youngest, age_gap))

    print(f"  Subjects with >=2 ages: {len(by_subject)}")
    print(f"  Directional pairs:      {len(pairs)}")

    t0 = time.time()
    results_detail: list[dict] = []

    # Target-specific ranks (does the SPECIFIC target photo appear in top-k?)
    tgt_r1 = tgt_r5 = tgt_r10 = 0
    # Same-subject ranks (does ANY photo of the same subject appear in top-k?)
    subj_r1 = subj_r5 = subj_r10 = 0
    tested = 0
    query_failures = 0

    gap_buckets: dict[str, list] = {"0-5": [], "6-10": [], "11-20": [], "21+": []}

    for i, (direction, subject_id, query, target, age_gap) in enumerate(pairs):
        query_age, query_file, query_vid = query
        target_age, target_file, target_vid = target

        fpath = FGNET_DIR / query_file
        search_results = process_and_search(str(fpath), top_k=TOP_K + 5)

        if search_results is None:
            query_failures += 1
            continue

        tested += 1

        # Exclude self-match from results
        filtered = [r for r in search_results if r["vector_id"] != query_vid]

        # Find target's rank among non-self results
        tgt_rank = None
        tgt_dist = None
        for idx, r in enumerate(filtered):
            if r["vector_id"] == target_vid:
                tgt_rank = idx + 1
                tgt_dist = r["distance"]
                break

        # Find first same-subject rank among non-self results
        subj_rank = None
        subj_dist = None
        for idx, r in enumerate(filtered):
            r_subj = subject_from_metadata(r["metadata"])
            if r_subj == subject_id:
                subj_rank = idx + 1
                subj_dist = r["distance"]
                break

        t_r1 = 1 if tgt_rank is not None and tgt_rank <= 1 else 0
        t_r5 = 1 if tgt_rank is not None and tgt_rank <= 5 else 0
        t_r10 = 1 if tgt_rank is not None and tgt_rank <= 10 else 0
        tgt_r1 += t_r1
        tgt_r5 += t_r5
        tgt_r10 += t_r10

        s_r1 = 1 if subj_rank is not None and subj_rank <= 1 else 0
        s_r5 = 1 if subj_rank is not None and subj_rank <= 5 else 0
        s_r10 = 1 if subj_rank is not None and subj_rank <= 10 else 0
        subj_r1 += s_r1
        subj_r5 += s_r5
        subj_r10 += s_r10

        if age_gap <= 5:
            bucket = "0-5"
        elif age_gap <= 10:
            bucket = "6-10"
        elif age_gap <= 20:
            bucket = "11-20"
        else:
            bucket = "21+"
        gap_buckets[bucket].append(
            {"t_r1": t_r1, "t_r5": t_r5, "t_r10": t_r10,
             "s_r1": s_r1, "s_r5": s_r5, "s_r10": s_r10}
        )

        results_detail.append(
            {
                "direction": direction,
                "subject": subject_id,
                "query_file": query_file,
                "query_age": query_age,
                "target_file": target_file,
                "target_age": target_age,
                "age_gap": age_gap,
                "target_rank": tgt_rank,
                "target_distance": round(tgt_dist, 4) if tgt_dist else None,
                "same_subject_rank": subj_rank,
                "same_subject_distance": round(subj_dist, 4) if subj_dist else None,
            }
        )

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(pairs) - i - 1) / rate
            print(
                f"  [{i+1}/{len(pairs)}] "
                f"Target R1={tgt_r1}/{tested} ({tgt_r1 / tested * 100:.1f}%) "
                f"Subj R1={subj_r1}/{tested} ({subj_r1 / tested * 100:.1f}%) "
                f"{elapsed:.1f}s, ETA {eta:.0f}s"
            )

    elapsed = time.time() - t0

    def pct(num, den):
        return round(num / den * 100, 1) if den > 0 else 0

    print(f"\n  Done in {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"  Pairs tested:    {tested}")
    print(f"  Query failures:  {query_failures}")
    print()
    print(f"  Target-specific (youngest <-> oldest photo):")
    print(f"    Rank-1:   {tgt_r1}/{tested} = {pct(tgt_r1, tested)}%")
    print(f"    Rank-5:   {tgt_r5}/{tested} = {pct(tgt_r5, tested)}%")
    print(f"    Rank-10:  {tgt_r10}/{tested} = {pct(tgt_r10, tested)}%")
    print()
    print(f"  Same-subject (any photo of same person, excl self):")
    print(f"    Rank-1:   {subj_r1}/{tested} = {pct(subj_r1, tested)}%")
    print(f"    Rank-5:   {subj_r5}/{tested} = {pct(subj_r5, tested)}%")
    print(f"    Rank-10:  {subj_r10}/{tested} = {pct(subj_r10, tested)}%")

    print("\n  By age gap (same-subject accuracy):")
    gap_summary: dict[str, dict] = {}
    for bucket, items in gap_buckets.items():
        if not items:
            continue
        n = len(items)
        gap_summary[bucket] = {
            "count": n,
            "target_rank1": pct(sum(x["t_r1"] for x in items), n),
            "target_rank5": pct(sum(x["t_r5"] for x in items), n),
            "target_rank10": pct(sum(x["t_r10"] for x in items), n),
            "subject_rank1": pct(sum(x["s_r1"] for x in items), n),
            "subject_rank5": pct(sum(x["s_r5"] for x in items), n),
            "subject_rank10": pct(sum(x["s_r10"] for x in items), n),
        }
        print(
            f"    {bucket:>6} years ({n:>3} pairs): "
            f"Tgt R1={gap_summary[bucket]['target_rank1']:.1f}%  "
            f"R5={gap_summary[bucket]['target_rank5']:.1f}%  "
            f"R10={gap_summary[bucket]['target_rank10']:.1f}%  |  "
            f"Subj R1={gap_summary[bucket]['subject_rank1']:.1f}%  "
            f"R5={gap_summary[bucket]['subject_rank5']:.1f}%  "
            f"R10={gap_summary[bucket]['subject_rank10']:.1f}%"
        )

    return {
        "tested": tested,
        "query_failures": query_failures,
        "target_rank1": pct(tgt_r1, tested),
        "target_rank5": pct(tgt_r5, tested),
        "target_rank10": pct(tgt_r10, tested),
        "subject_rank1": pct(subj_r1, tested),
        "subject_rank5": pct(subj_r5, tested),
        "subject_rank10": pct(subj_r10, tested),
        "by_age_gap": gap_summary,
        "detail": results_detail,
        "time_seconds": round(elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Phase 4: False Positive Analysis
# ---------------------------------------------------------------------------

def phase4_false_positives(enrolled: list) -> dict:
    print("\n" + "=" * 60)
    print("PHASE 4: False Positive Analysis")
    print("=" * 60)

    config = get_config()
    print(f"  Thresholds: exact<{config.threshold_exact}, relative<{config.threshold_relative}")

    t0 = time.time()
    total_queries = 0
    query_failures = 0
    fp_exact = 0
    fp_relative = 0
    total_cross = 0

    sample = enrolled[::3]
    print(f"  Sampling {len(sample)} queries (every 3rd enrolled image)")

    fp_details: list[dict] = []

    for i, (filename, subject_id, age, vector_id) in enumerate(sample):
        fpath = FGNET_DIR / filename
        results = process_and_search(str(fpath), top_k=TOP_K)

        if results is None:
            query_failures += 1
            continue

        total_queries += 1

        for r in results:
            r_subject = subject_from_metadata(r["metadata"])
            if r_subject is None or r_subject == subject_id:
                continue

            total_cross += 1
            dist = r["distance"]

            if dist < config.threshold_exact:
                fp_exact += 1
                if len(fp_details) < 100:
                    fp_details.append(
                        {
                            "query_file": filename,
                            "query_subject": subject_id,
                            "matched_subject": r_subject,
                            "distance": round(dist, 4),
                            "classification": "Exact Match (FP)",
                        }
                    )
            elif dist <= config.threshold_relative:
                fp_relative += 1
                if len(fp_details) < 100:
                    fp_details.append(
                        {
                            "query_file": filename,
                            "query_subject": subject_id,
                            "matched_subject": r_subject,
                            "distance": round(dist, 4),
                            "classification": "Relative Match (FP)",
                        }
                    )

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(sample) - i - 1) / rate
            print(
                f"  [{i+1}/{len(sample)}] "
                f"FP exact={fp_exact} FP relative={fp_relative} "
                f"cross-subject={total_cross} "
                f"{elapsed:.1f}s, ETA {eta:.0f}s"
            )

    elapsed = time.time() - t0
    fp_exact_rate = fp_exact / total_cross * 100 if total_cross > 0 else 0
    fp_relative_rate = fp_relative / total_cross * 100 if total_cross > 0 else 0

    print(f"\n  Done in {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"  Queries:                  {total_queries}")
    print(f"  Query failures:           {query_failures}")
    print(f"  Cross-subject results:    {total_cross}")
    print(f"  False Exact Matches:      {fp_exact} ({fp_exact_rate:.2f}% of cross-subject)")
    print(f"  False Relative Matches:   {fp_relative} ({fp_relative_rate:.2f}% of cross-subject)")
    print(f"  Total False Positives:    {fp_exact + fp_relative} ({fp_exact_rate + fp_relative_rate:.2f}%)")

    return {
        "queries": total_queries,
        "query_failures": query_failures,
        "cross_subject_results": total_cross,
        "fp_exact": fp_exact,
        "fp_relative": fp_relative,
        "fp_exact_rate": round(fp_exact_rate, 2),
        "fp_relative_rate": round(fp_relative_rate, 2),
        "thresholds": {
            "exact": config.threshold_exact,
            "relative": config.threshold_relative,
        },
        "details": fp_details,
        "time_seconds": round(elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  ChronoFace FG-NET Evaluation")
    print("=" * 60)
    print(f"  Dataset:  {FGNET_DIR}")
    print(f"  ChromaDB: {os.environ['CHRONOFACE_CHROMA_PATH']}")
    print(f"  Top-K:    {TOP_K}")

    chroma_path = os.environ["CHRONOFACE_CHROMA_PATH"]
    shutil.rmtree(chroma_path, ignore_errors=True)

    t_total = time.time()

    enrolled, failures, t1 = phase1_enrollment()
    phase2 = phase2_self_match(enrolled)
    phase3 = phase3_age_cross_matching(enrolled)
    phase4 = phase4_false_positives(enrolled)

    t_total = time.time() - t_total

    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Total time:            {t_total:.1f}s ({t_total / 60:.1f} min)")
    print(f"  Enrollment:            {len(enrolled)}/1002 succeeded")
    print(f"  Self-match rate:       {phase2['self_match_rate']}%")
    print(f"  Target cross-match:    R-1={phase3['target_rank1']}%  R-5={phase3['target_rank5']}%  R-10={phase3['target_rank10']}%")
    print(f"  Same-subject match:    R-1={phase3['subject_rank1']}%  R-5={phase3['subject_rank5']}%  R-10={phase3['subject_rank10']}%")
    print(
        f"  False positive rate:   {phase4['fp_exact_rate'] + phase4['fp_relative_rate']}% "
        f"(of cross-subject results)"
    )
    print("=" * 60)

    results = {
        "dataset": "FG-NET",
        "total_images": 1002,
        "total_subjects": 82,
        "total_time_seconds": round(t_total, 1),
        "phase1_enrollment": {
            "enrolled": len(enrolled),
            "failed": len(failures),
            "failures": failures,
            "time_seconds": round(t1, 1),
        },
        "phase2_self_match": phase2,
        "phase3_age_cross_matching": phase3,
        "phase4_false_positives": phase4,
    }

    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n  Full results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
