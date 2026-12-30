"""Export the fixed AOD-4 baseline to YOLO image lists and labels."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from aod4 import COCO, SPLITS, ensure_aod4

ROOT = Path(__file__).resolve().parents[1]
READY = ROOT / "aod_ready"
SPLIT_MANIFEST = ROOT / "data/aod4/real_split.csv"
SCENARIO = READY / "scenarios" / "01_baseline"
CLASSES = {"bird": 0, "drone": 1}


def real_records():
    with SPLIT_MANIFEST.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    counts = Counter(int(row["fold"]) for row in records)
    if counts != {0: 600, **dict.fromkeys(range(1, 6), 480)}:
        raise ValueError(f"Unexpected fold sizes: {counts}")
    for field in ("id", "sha"):
        if len({row[field] for row in records}) != len(records):
            raise ValueError(f"Duplicate {field} in real_split.csv")
    groups = defaultdict(set)
    for row in records:
        groups[row["group"]].add(row["fold"])
    if any(len(folds) != 1 for folds in groups.values()):
        raise ValueError("A source group appears in multiple folds")
    return records


def export_split(raw, split, records):
    path = raw / COCO / split / "_annotations.coco.json"
    coco = json.loads(path.read_text(encoding="utf-8"))
    by_name = {image["file_name"]: image for image in coco["images"]}
    labels = {cat["id"]: cat["name"].lower() for cat in coco["categories"]}
    by_image = defaultdict(list)
    for box in coco["annotations"]:
        by_image[box["image_id"]].append(box)

    for row in records:
        if row["split"] != split:
            continue
        info = by_name[row["file_name"]]
        width, height = info["width"], info["height"]
        if (width, height) != (int(row["width"]), int(row["height"])):
            raise ValueError(f"Image dimensions differ for {row['id']}")
        lines = []
        for box in by_image[info["id"]]:
            cls = CLASSES[labels[box["category_id"]]]
            x, y, w, h = box["bbox"]
            if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
                raise ValueError(f"Invalid frame annotation for {row['id']}")
            coords = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
            lines.append(f"{cls} " + " ".join(f"{value:.9f}" for value in coords))
        if not lines:
            raise ValueError(f"No objects for {row['id']}")

        source = raw / "Images" / split / row["file_name"]
        image = READY / "images" / f"{row['id']}.jpg"
        label = READY / "labels" / f"{row['id']}.txt"
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha"]:
            raise ValueError(f"File checksum differs for {row['id']}")
        if image.exists():
            if hashlib.sha256(image.read_bytes()).hexdigest() != row["sha"]:
                raise ValueError(f"Existing output differs from source: {image}")
        else:
            try:
                image.hardlink_to(source)
            except OSError:
                copyfile(source, image)
        label.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_lists(folder, train, evaluation, final=False):
    folder.mkdir(parents=True, exist_ok=True)
    split_name = "test" if final else "val"
    for name, rows in (("train", train), (split_name, evaluation)):
        (folder / f"{name}.txt").write_text("\n".join(map(str, rows)) + "\n", encoding="utf-8")

    # Ultralytics requires a validation entry. For the final fit use the training
    # list there so that automatic validation cannot inspect the held-out test.
    val_list = "train.txt" if final else "val.txt"
    data = (
        f"path: {json.dumps(str(folder))}\n"
        f"train: train.txt\nval: {val_list}\n"
    )
    if final:
        data += "test: test.txt\n"
    data += "names:\n  0: bird\n  1: drone\n"
    (folder / "data.yaml").write_text(data, encoding="utf-8")
    print(f"{folder.name}: train={len(train)}, {split_name}={len(evaluation)}")


def main():
    records = real_records()
    raw = ensure_aod4(ROOT)
    READY.mkdir(exist_ok=True)
    split = READY / "real_split.csv"
    if split.exists() and split.read_bytes().splitlines() != SPLIT_MANIFEST.read_bytes().splitlines():
        raise ValueError(f"{split} differs from the fixed experiment split")
    copyfile(SPLIT_MANIFEST, split)
    for name in ("images", "labels"):
        (READY / name).mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        export_split(raw, split, records)
    images = {row["id"]: READY / "images" / f'{row["id"]}.jpg' for row in records}
    development = [row for row in records if row["fold"] != "0"]
    for fold in map(str, range(1, 6)):
        train = [row for row in development if row["fold"] != fold]
        val = [row for row in development if row["fold"] == fold]
        write_lists(SCENARIO / f"fold{fold}", [images[row["id"]] for row in train],
                    [images[row["id"]] for row in val])
    test = [row for row in records if row["fold"] == "0"]
    write_lists(SCENARIO / "final", [images[row["id"]] for row in development],
                [images[row["id"]] for row in test], final=True)


if __name__ == "__main__":
    main()
