"""Собрать смешанную партию из 750 новых и 250 шаблонных отзывов."""

import argparse
import csv
import json
import random

import numpy as np

if __package__:
    from .prepare_rureviews import LABELS, REVIEWS, annotations, normalize
else:
    from prepare_rureviews import LABELS, REVIEWS, annotations, normalize


OUTPUT = REVIEWS / "synthetic_reviews_mix.csv"
HEADER = ("id", "text", "label", "source", "source_id")


def first_batch():
    templates = json.loads((REVIEWS / "templates.json").read_text(encoding="utf-8"))
    rng = random.Random(730)
    rows = []
    for label, count in zip(LABELS, (333, 334, 333), strict=True):
        cores = [item[label] + "." for item in templates["material"]]
        pool = cores.copy()
        pool.extend(f"{core} {tail}" for core in cores for tail in templates["tails"][label])
        pool.extend(f"{intro} {core}" for intro in templates["contexts"] for core in cores)
        rng.shuffle(pool)
        rows.extend((text, label) for text in pool[:count])
    rng.shuffle(rows)
    return [(f"S{i:04}", text, label) for i, (text, label) in enumerate(rows, 1)]


def new_batch():
    lines = (REVIEWS / "scenes.txt").read_text(encoding="utf-8").splitlines()
    if len(lines) != 250:
        raise ValueError("В scenes.txt должно быть 250 строк")
    for i, line in enumerate(lines, 1):
        # В исходной партии эти две опечатки исправлялись при сборке CSV.
        line = line.replace("У шароварах", "В шароварах").replace("Атлас вся", "Атлас весь")
        for label, text in zip(LABELS, line.split("|"), strict=True):
            yield text, label, "new", f"scene_{i}_{label}"


def sample(rows, count):
    # В исходном эксперименте каждая выборка pandas.sample начиналась с seed 384.
    indices = np.random.RandomState(384).choice(len(rows), count, replace=False)
    return [rows[i] for i in indices]


def text_keys(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return {normalize(row["text"]) for row in csv.DictReader(src)}


def mixed_batch():
    rows = list(new_batch())
    excluded = {normalize(row["text"]) for row in annotations()}
    excluded.update(text_keys(REVIEWS / "real.csv"))
    seen = excluded | {normalize(row[0]) for row in rows}
    old = [row for row in first_batch() if normalize(row[1]) not in seen]
    for label, count in zip(LABELS, (83, 84, 83), strict=True):
        candidates = [row for row in old if row[2] == label]
        for source_id, text, _ in sample(candidates, count):
            rows.append((text, label, "first_batch", source_id))

    keys = {normalize(row[0]) for row in rows}
    if len(keys) != 1000 or "" in keys:
        raise ValueError("Ожидалось 1 000 уникальных непустых отзывов")
    if keys & (excluded | text_keys(REVIEWS / "holdout.csv")):
        raise ValueError("Синтетические тексты пересекаются с реальными или ручными отзывами")
    return [(f"M{i:04}", *row) for i, row in enumerate(sample(rows, len(rows)), 1)]


def generate(check=False):
    expected = [HEADER, *mixed_batch()]
    if check:
        with OUTPUT.open(encoding="utf-8-sig", newline="") as src:
            if list(map(tuple, csv.reader(src))) != expected:
                raise ValueError(f"Состав или порядок строк не совпадает с {OUTPUT.name}")
    else:
        with OUTPUT.open("w", encoding="utf-8-sig", newline="") as dest:
            csv.writer(dest, lineterminator="\n").writerows(expected)
    print(f"{OUTPUT.name}: {len(expected) - 1}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Сверить строки без перезаписи")
    generate(parser.parse_args().check)
