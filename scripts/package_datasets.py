"""Собрать два архива из подготовленных выборок без запуска ноутбуков."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

if __package__:
    from .prepare_annotation_tasks import indexed
    from .prepare_rureviews import DATA, annotations, normalize, training_additions
else:
    from prepare_annotation_tasks import indexed
    from prepare_rureviews import DATA, annotations, normalize, training_additions


ROOT = DATA.parent
OUT = ROOT / "dataset_archives"
READY = ROOT / "aod_ready"
RESULTS = ROOT / "rureviews_results"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def table(rows, columns):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, columns.split(), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def task_files(kind):
    folder = DATA / "tasks" / f"{kind}s"
    tasks = folder / f"{kind}_tasks.json"
    files = [tasks, folder / "labeling_interface.xml"]
    for who in ("egor", "nikita"):
        files.append(DATA / "annotations" / who / f"{kind}_markup_{who}.json")
    if kind == "image":
        files.append(folder / "labeling_interface_nikita.xml")
    return files, [row["data"] for row in json.loads(tasks.read_text(encoding="utf-8"))]


def aod4():
    files, tasks = task_files("image")
    synthetic_dir = DATA / "synthetic/aod4/full"
    scenarios_dir = READY / "scenarios"
    split_file = READY / "real_split.csv"
    audit_file = READY / "manual_audit.csv"
    manifest_file = synthetic_dir / "metadata.csv"
    summary_file = scenarios_dir / "summary.csv"
    files.extend([split_file, audit_file, manifest_file, summary_file])
    real = read_csv(split_file)
    audit = read_csv(audit_file)
    synthetic = read_csv(manifest_file)
    summary = read_csv(summary_file)
    folds = {row["id"]: int(row["fold"]) for row in real}
    human = {"H_" + Path(row["file"]).stem for row in audit if row["accepted"] == "True"}
    sources = {row["image_id"]: row for row in synthetic}
    check(len(folds) == len(real) == 3000, "Expected 3000 distinct original frames")
    check(len(human) == len(audit) == 103, "Expected 103 accepted manual photos")
    check(len(sources) == len(synthetic) == 3000, "Expected 3000 distinct synthetic frames")
    check({str(t["sample_id"]): t["file_name"] for t in tasks} ==
          {row["sample_id"]: row["file"] for row in audit}, "Manual audit and tasks differ")

    groups = {}
    originals = {row["id"]: row for row in real}
    for row in real:
        check(groups.setdefault(row["group"], row["fold"]) == row["fold"],
              "An original source group appears in more than one fold")
    for row in synthetic:
        original = originals[row["source_id"]]
        check(original["fold"] != "0" and (original["group"], original["fold"]) ==
              (row["source_group"], row["fold"]), f"Invalid synthetic source for {row['image_id']}")
    check(sum(row["folder"] == "augmented" for row in synthetic) == 750
          and sum(row["folder"] == "generated" for row in synthetic) == 2250,
          "Expected 750 augmentations and 2250 generated scenes")

    parts = {f"fold{i}": i for i in range(1, 6)} | {"final": 0}
    names = {row["scenario"] for row in summary}
    check(len(names) == 6 and len(summary) == 36 and
          {(row["scenario"], row["split"]) for row in summary} ==
          {(name, split) for name in names for split in parts},
          "Expected six scenarios with five folds and a final split")

    def listed(path):
        ids = [Path(line).stem for line in path.read_text(encoding="utf-8").splitlines()]
        check(len(ids) == len(set(ids)), f"Duplicate image in {path}")
        return set(ids)

    for row in summary:
        split = row["split"]
        fold = parts[split]
        folder = scenarios_dir / row["scenario"] / split
        evaluation_name = "test" if fold == 0 else "val"
        train = listed(folder / "train.txt")
        evaluation = listed(folder / f"{evaluation_name}.txt")
        check(train <= folds.keys() | human | sources.keys(), f"Unknown frame in {folder}")
        check(evaluation == {key for key, value in folds.items() if value == fold},
              f"Incorrect evaluation split in {folder}")
        check(train & folds.keys() == {key for key, value in folds.items() if value not in {0, fold}},
              f"Incorrect original training split in {folder}")
        check(len(train) == int(row["train"]) and len(train & human) == int(row["manual"]),
              f"Wrong training size in {folder}")
        check(all(int(sources[key]["fold"]) != fold for key in train & sources.keys()),
              f"Synthetic data leaks into evaluation in {folder}")

    for key in sorted(folds.keys() | human):
        files.extend([READY / "images" / f"{key}.jpg", READY / "labels" / f"{key}.txt"])
    for key, row in sources.items():
        folder = synthetic_dir / row["folder"]
        files.extend([folder / "images" / f"{key}.jpg", folder / "labels" / f"{key}.txt"])
    files.extend(sorted((READY / "lists").glob("*_H.txt")))

    description = """# AOD-4. Current YOLO26n series

The archive contains 3,000 original frames, 103 double-annotated manual photos
and 3,000 synthetic frames. YOLO labels use class 0 for birds and 1 for drones.
The real_split.csv manifest fixes five validation folds and the held-out test.
The synthetic metadata records the source image, group, fold and method.

Extract the archive into the project root and run
python scripts/prepare_aod4_scenarios.py to write machine-local YOLO paths.
No training runs, weights or plots are required to rebuild the scenario lists.
"""
    return files, {"README.md": description.encode("utf-8")}


def rureviews():
    files, tasks = task_files("review")
    folder = DATA / "rureviews"
    files.extend(folder / name for name in (
        "real.csv", "holdout.csv", "synthetic_reviews_mix.csv", "LICENSE-RuReviews.txt",
        "README.md", "scenes.txt", "templates.json",
    ))
    files.extend([RESULTS / "control_ids.csv", RESULTS / "splits.csv"])
    files.extend(DATA / "reviews" / f"wb_{int(t['source_review_id'])}.json" for t in tasks)

    real = read_csv(folder / "real.csv")
    synthetic = read_csv(folder / "synthetic_reviews_mix.csv")
    holdout = read_csv(folder / "holdout.csv")
    audit = list(annotations())
    check({t["sample_id"]: t["text"] for t in tasks} == {r["id"]: r["text"] for r in audit},
          "Задания и разметка отзывов различаются")
    manual = []
    for row in audit:
        row["accepted"] = row["egor"] == row["nikita"]
        if row["accepted"]:
            manual.append(dict(row, label=row["egor"]))
    inputs = real + synthetic + audit + holdout
    texts = {normalize(row["text"]) for row in inputs}
    check("" not in texts and len(texts) == len(inputs) == len({r["id"] for r in inputs}),
          "Пустые отзывы, повторы текста или ID")

    control = [row["id"] for row in read_csv(RESULTS / "control_ids.csv")]
    check(len(set(control)) == len(control) == len(manual), "Обновите control_ids.csv после изменения разметки")
    by_id = {row["id"]: row for row in synthetic}
    variants = training_additions(manual, synthetic, [by_id[key] for key in control])
    base = {row["id"]: row for row in real}
    splits = read_csv(RESULTS / "splits.csv")
    dev = {row["id"] for row in splits if row["split"] == "test" and row["role"] == "train"}
    generated = {
        "rureviews_results/manual_audit.csv": table(audit, "id text product egor nikita accepted"),
    }
    all_rows = []
    for origin, rows in (("R", real), ("H", manual), ("S", synthetic), ("holdout", holdout)):
        for row in rows:
            part = "holdout" if origin == "holdout" else "train"
            if origin == "R" and row["id"] not in dev:
                part = "test"
            all_rows.append(dict(row, origin=origin, part=part))
    generated["data.csv"] = table(all_rows, "id text label origin part")

    validation = []
    for split in ("1", "2", "3", "4", "5", "test"):
        rows = [r for r in splits if r["split"] == split]
        train, evaluation = ([r["id"] for r in rows if r["role"] == role] for role in ("train", "eval"))
        expected = set(base) if split == "test" else dev
        check(set(train + evaluation) == expected and len(train + evaluation) == len(expected),
              f"Ошибка разбиения RuReviews {split}")
        tag = "final" if split == "test" else f"fold{split}"
        if split != "test":
            validation.extend(evaluation)
        generated[f"eval/{tag}.csv"] = table([base[key] for key in evaluation], "id text label")
        for name, additions in variants.items():
            training = [base[key] for key in train]
            for group in additions:
                training.extend(group)
            generated[f"train/{tag}/{name}.csv"] = table(training, "id text label")
    check(sorted(validation) == sorted(dev), "Нарушена кросс-валидация RuReviews")

    description = f"""# RuReviews. Классификация тональности

В data.csv объединены {len(all_rows)} отзывов. Столбец part отделяет обучение
от основного теста и дополнительной проверки holdout. В признаки входит только text.
Метки label принимают значения positive, neutral и negative.

* R — {len(real)} отзывов [RuReviews](https://github.com/sismetanin/rureviews),
  С. Сметанин и М. Комаров, 2019. Лицензия Apache 2.0 в data/rureviews/LICENSE-RuReviews.txt.
* H — {len(manual)} совпавших оценок из {len(audit)} пар. Источник —
  [WB Review Dataset](https://huggingface.co/datasets/Hplss/wb-review-dataset),
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  В data/annotations хранятся ответы Егора Белехова и Никиты Смирнова,
  в data/tasks — задания без ответов, в data/reviews — те же задания по одному.
  В manual_audit.csv сохранены все пары оценок.
* S — {len(synthetic)} синтетических отзывов. В synthetic_reviews_mix.csv указаны
  исходные партии и ID. В R+S_control и R+H+S_control входят одни и те же
  {len(control)} синтетических отзывов из control_ids.csv.
* holdout — {len(holdout)} других отзывов RuReviews для дополнительной проверки.

Шесть вариантов обучения для каждого фолда и финального запуска находятся в train.
Одинаковые для всех вариантов проверочные выборки лежат в eval. В splits.csv
итоговому запуску final соответствует split=test. Дополнительная проверка
находится в data/rureviews/holdout.csv. В data/rureviews/README.md описан отбор
и даны ссылки на код в основном репозитории.
"""
    generated["README.md"] = description.encode()
    return files, generated


def package(name, build):
    files, generated = build()
    entries = {path.relative_to(ROOT).as_posix(): path for path in files}
    entries.update(generated)
    check(len(entries) == len(files) + len(generated), "Повторы путей в архиве")
    OUT.mkdir(exist_ok=True)
    dest = OUT / f"{name}.zip"
    with TemporaryDirectory(dir=OUT) as tmp:
        archive = Path(tmp) / dest.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for key, item in sorted(entries.items()):
                if isinstance(item, Path):
                    check(item.stat().st_size > 0, f"Пустой файл {key}")
                    z.write(item, key, compress_type=ZIP_STORED if key.endswith(".jpg") else ZIP_DEFLATED)
                else:
                    z.writestr(key, item)
        with ZipFile(archive) as z:
            check(sorted(z.namelist()) == sorted(entries), "Состав архива изменился")
            broken = z.testzip()
            check(broken is None, f"Ошибка CRC в {broken}")
        archive.replace(dest)
    with dest.open("rb") as src:
        checksum = hashlib.file_digest(src, "sha256")
    print(f"{dest.name}: {len(entries)} файлов, SHA-256 {checksum.hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("aod4", "rureviews", "all"), default="all")
    args = parser.parse_args()
    if args.dataset in ("all", "rureviews"):
        package("RuReviews", rureviews)
    if args.dataset in ("all", "aod4"):
        package("AOD-4", aod4)
