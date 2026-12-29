"""Export YOLO datasets for the six AOD-4 enrichment scenarios."""
import csv
from pathlib import Path
import random

from prepare_aod4_baseline import READY, ROOT, real_records, write_lists

SCENARIOS_DIR = READY / "scenarios"
SYNTHETIC = ROOT / "data/synthetic/aod4/full"
SEED = 42


def load_synthetic(originals):
    with (SYNTHETIC / "metadata.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 3000 or len({row["image_id"] for row in rows}) != 3000:
        raise ValueError("Expected 3000 distinct synthetic image IDs")
    for row in rows:
        source = originals[row["source_id"]]
        if source["fold"] == "0" or (row["fold"], row["source_group"]) != (
            source["fold"], source["group"]
        ):
            raise ValueError(f"Synthetic source mismatch for {row['image_id']}")
    return sorted(rows, key=lambda row: row["image_id"])


def image_path(image_id, folder=READY):
    path = folder / "images" / f"{image_id}.jpg"
    label = folder / "labels" / f"{image_id}.txt"
    if not path.is_file() or not label.is_file() or label.stat().st_size == 0:
        raise ValueError(f"Missing image or YOLO annotation for {path}")
    return path


def matched_synthetic(rows, fold, originals):
    # Keep both methods and classes. With 103 images, 25 augmented images
    # are the largest integer count that stays within one quarter.
    rng = random.Random(SEED + fold)
    result = []
    for folder, bird_count, drone_count in (
        ("augmented", 7, 18),
        ("generated", 23, 55),
    ):
        for kind, count in (("bird", bird_count), ("drone", drone_count)):
            candidates = [
                row for row in rows
                if row["folder"] == folder and originals[row["source_id"]]["kind"] == kind
            ]
            result.extend(rng.sample(candidates, count))
    return sorted(result, key=lambda row: row["image_id"])


def main():
    records = real_records()
    originals = {row["id"]: row for row in records}
    real = {key: image_path(key) for key in originals}
    synthetic = load_synthetic(originals)
    synthetic_paths = {
        row["image_id"]: image_path(row["image_id"], SYNTHETIC / row["folder"])
        for row in synthetic
    }
    part_counts = {folder: sum(r["folder"] == folder for r in synthetic)
                   for folder in ("augmented", "generated")}
    if part_counts != {"augmented": 750, "generated": 2250}:
        raise ValueError(f"Unexpected synthetic bank sizes: {part_counts}")

    summary = []
    for fold in [1, 2, 3, 4, 5, 0]:
        final = fold == 0
        split = "final" if final else f"fold{fold}"
        evaluation = [real[r["id"]] for r in records if int(r["fold"]) == fold]
        base = [real[r["id"]] for r in records if r["fold"] not in {"0", str(fold)}]
        human_ids = (READY / "lists" / f"{split}_H.txt").read_text().splitlines()
        if len(human_ids) != 103 or len(set(human_ids)) != 103 or not all(
            key.startswith("H_") for key in human_ids
        ):
            raise ValueError(f"Expected 103 unique manual photos in {split}")
        human = [image_path(key) for key in human_ids]
        allowed = [r for r in synthetic if int(r["fold"]) != fold]
        matched = matched_synthetic(allowed, fold, originals)
        scenarios = [
            ("01_baseline", [], []),
            ("02_manual", human, []),
            ("03_synthetic_matched", [], matched),
            ("04_manual_synthetic_matched", human, matched),
            ("05_synthetic_full", [], allowed),
            ("06_manual_synthetic_full", human, allowed),
        ]
        for name, manual, extra in scenarios:
            train = base + manual + [synthetic_paths[r["image_id"]] for r in extra]
            if len(set(train)) != len(train) or set(train).intersection(evaluation):
                raise ValueError(f"Invalid train/evaluation separation in {name}/{split}")
            write_lists(SCENARIOS_DIR / name / split, train, evaluation, final)
            augmented = sum(r["folder"] == "augmented" for r in extra)
            summary.append(dict(
                scenario=name, split=split, real=len(base), manual=len(manual),
                augmented=augmented, generated=len(extra)-augmented, train=len(train),
                validation=0 if final else len(evaluation), test=len(evaluation) if final else 0,
            ))
    with (SCENARIOS_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
