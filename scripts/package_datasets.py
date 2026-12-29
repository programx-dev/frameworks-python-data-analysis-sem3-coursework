"""Собрать два архива из подготовленных выборок без запуска ноутбуков."""

import argparse
import csv
import hashlib
import io
import json
import re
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


def check_scenes(parents):
    """Проверить банк один раз, даже если сцена используется в нескольких фолдах."""
    from PIL import Image

    labels = READY / "labels"
    for key, parent in parents.items():
        with Image.open(READY / "images" / f"{key}.jpg") as image:
            check(image.format == "JPEG" and image.size == (320, 320), f"{key}: ожидается JPEG 320×320")
            image.load()
        lines = (labels / f"{key}.txt").read_text(encoding="utf-8").splitlines()
        check(len(lines) == 1 and len(lines[0].split()) == 5, f"{key}: нужна одна рамка YOLO")
        cls, *coords = lines[0].split()
        x, y, w, h = map(float, coords)
        check(0 < w <= 1 and 0 < h <= 1 and w / 2 <= x <= 1 - w / 2 and h / 2 <= y <= 1 - h / 2,
              f"{key}: некорректная рамка {lines[0]}")
        source = (labels / f"{parent}.txt").read_text(encoding="utf-8").splitlines()
        check(cls in {"0", "1"} and any(row.split()[:1] == [cls] for row in source),
              f"{key}: класс {cls} отсутствует на исходном кадре {parent}")


def aod4():
    files, tasks = task_files("image")
    files.extend(READY / name for name in ("real_split.csv", "synthetic.csv", "manual_audit.csv"))
    real = read_csv(READY / "real_split.csv")
    synthetic = read_csv(READY / "synthetic.csv")
    audit = read_csv(READY / "manual_audit.csv")
    folds = {row["id"]: int(row["fold"]) for row in real}
    parents = {row["id"]: row["parent"] for row in synthetic}
    human = {"H_" + Path(row["file"]).stem for row in audit if row["accepted"] == "True"}
    check(len(folds) == len(real) == len({row["sha"] for row in real}), "Повтор кадра AOD-4")
    check(len(parents) == len(synthetic), "Повтор ID в synthetic.csv")
    check(len(human) == 103, "Ожидалось 103 принятых фотографий H")
    check(set(parents.values()) <= set(folds), "Неизвестный источник в synthetic.csv")
    names = {str(t["sample_id"]): t["file_name"] for t in tasks}
    check(names == {r["sample_id"]: r["file"] for r in audit}, "Аудит и задания не совпадают")
    nikita = indexed("image", "nikita")
    accepted = {int(row["sample_id"]) for row in audit if row["accepted"] == "True"}
    agreed = {int(row["sample_id"]) for row in audit if not row["reason"]}
    sources = []
    pending = []
    for task in tasks:
        sid = task["sample_id"]
        meta = nikita[sid].get("meta", {})
        sources.append(dict(
            task, accepted_by_boxes=sid in agreed,
            requires_human_review=meta.get("requires_human_review", ""),
            human_reviewed=meta.get("human_reviewed", ""),
            annotation_origin=meta.get("annotation_origin", ""),
        ))
        if sid in accepted and meta.get("requires_human_review"):
            pending.append(sid)
    pending.sort()
    pending_ids = ", ".join(map(str, pending))
    if len(pending) > 1 and pending[-1] - pending[0] + 1 == len(pending):
        pending_ids = f"{pending[0]}–{pending[-1]}"
    review_note = (f"Ожидают проверки: {pending_ids}." if pending else "Нет снимков с открытым запросом проверки.")
    groups = {}
    for row in real:
        group, fold = row["group"], row["fold"]
        check(groups.setdefault(group, fold) == fold, f"Группа {group} попала в разные фолды")

    # Берём только идентификаторы из списков, даже если на диске остались старые файлы.
    selected = set()
    for fold in range(6):
        tag = f"fold{fold}" if fold else "final"
        parts = {}
        for role in ("R", "H", "S", "C", "eval", "small_R", "small_S"):
            path = READY / "lists" / f"{tag}_{role}.txt"
            files.append(path)
            ids = path.read_text(encoding="utf-8").splitlines()
            check(ids and len(ids) == len(set(ids)), f"Пустой список или повторы в {path}")
            parts[role] = set(ids)
            selected.update(ids)
        train = {key for key, n in folds.items() if n > 0 and n != fold}
        check(parts["R"] == train, f"{tag} — неверный состав обучения")
        check(parts["eval"] == {k for k, n in folds.items() if n == fold}, f"{tag} — неверная проверка")
        check(parts["H"] == human, f"{tag} — проверьте ручную разметку")
        check(len(parts["S"]) == 3000 and parts["S"] <= parents.keys(),
              f"{tag} — ожидается 3 000 сцен из synthetic.csv")
        check(parts["C"] <= parts["S"] and len(parts["C"]) == len(human), f"{tag} — неверный контроль")
        check(parts["small_R"] <= train and len(parts["small_R"]) == 200, f"{tag} — малая выборка")
        check(len(parts["small_S"]) == len(human) and parts["small_S"] <= parents.keys() and
              {parents[k] for k in parts["small_S"]} <= parts["small_R"], f"{tag} — источники малой серии")
        check({parents[k] for k in parts["S"]} <= train, f"{tag} — утечка через аугментацию")
    check(selected == set(folds) | human | set(parents), "Списки AOD-4 расходятся с таблицами")
    for key in sorted(selected):
        check(re.fullmatch(r"[RS]\d+|H_IMG_(BIRD|DRONE)_\d+", key), f"Неизвестный ID {key}")
        files.extend([READY / "images" / f"{key}.jpg", READY / "labels" / f"{key}.txt"])
    check_scenes(parents)

    description = f"""# AOD-4. Детекция птиц и дронов

В aod_ready/images и aod_ready/labels лежат {len(selected)} пар JPG и TXT.
Строка YOLO содержит класс (0 — птица, 1 — дрон), центр X и Y, ширину и высоту
в долях кадра. Имя без расширения служит ID.

* R — {len(real)} кадров из [AOD 4](https://data.mendeley.com/datasets/cd5z895tr2/1)
  (Vama Soni, Dhruval Shah, Jeel Joshi, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
  Отобраны кадры с птицами и дронами, изображения пересохранены в JPEG,
  рамки COCO переведены в YOLO. В real_split.csv указаны исходное имя, SHA-256
  исходного файла, группа и номер фолда. Нулевой фолд оставлен для теста.
* H — автоматический отбор по совпадению классов, числа и расположения рамок.
  В него вошли {len(human)} из {len(audit)} фотографий. {review_note}
  Ещё {len(audit) - len(human)} снимков
  исключены из-за расхождений в разметке. Причины указаны в manual_audit.csv.
  К имени файла добавлен префикс H_, координаты совпавших рамок усреднены.
  В manual_sources.csv для каждого sample_id приведены источник, автор и лицензия.
  Столбец accepted_by_boxes показывает только результат автоматического отбора.
  Поля requires_human_review, human_reviewed и annotation_origin перенесены из meta в экспорте
  Никиты. Пустое поле означает отсутствие записи в исходных метаданных.
  Исходные ответы Егора Белехова и Никиты Смирнова находятся в data/annotations,
  задания Label Studio — в data/tasks. В заданиях сохранены пути к оригиналам проекта.
* S — {len(synthetic)} сцен для всех разбиений вместе. В synthetic.csv записаны источник и seed.
  На каждой сцене 320 × 320 одна рамка. Класс объекта сохранён с исходной фотографии.

В lists для каждого фолда и final берите отдельные списки.
Малая серия использует 200 кадров small_R и добавки H, small_S по 103 кадра или обе сразу.
Полная серия использует R отдельно и вместе с 3 000 сцен S. C оставлен для совместимости.
Файл eval содержит валидацию для фолда или тест для final. Списки фолдов пересекаются.
"""
    return files, {
        "README.md": description.encode(),
        "aod_ready/manual_sources.csv": table(
            sources, "sample_id file_name author source_url license image_sha256 "
            "accepted_by_boxes requires_human_review human_reviewed annotation_origin",
        ),
    }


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
