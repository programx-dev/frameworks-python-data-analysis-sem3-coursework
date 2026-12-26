"""Подготовить две непересекающиеся выборки из исходного RuReviews."""

import argparse
import csv
import random
import re
import unicodedata

if __package__:
    from .prepare_annotation_tasks import DATA, indexed
else:
    from prepare_annotation_tasks import DATA, indexed


REVIEWS = DATA / "rureviews"
RAW = DATA / "raw/rureviews/women-clothing-accessories.3-class.balanced.csv"
LABELS = ("positive", "neutral", "negative")


def training_additions(manual, synthetic, control):
    """Группы отзывов, добавляемые к R в обучении, анализе и архиве."""
    return {
        "R": (),
        "R+H": (manual,),
        "R+S_control": (control,),
        "R+H+S_control": (manual, control),
        "R+S": (synthetic,),
        "R+H+S": (manual, synthetic),
    }


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(re.findall(r"\w+", text))


def answer(task):
    annotation, = [a for a in task["annotations"] if not a.get("was_cancelled")]
    result, = [r for r in annotation["result"] if r["type"] == "choices"]
    label, = result["value"]["choices"]
    if label not in LABELS:
        raise ValueError(f"Неизвестная тональность {label}")
    return label


def annotations():
    egor, nikita = [indexed("review", name) for name in ("egor", "nikita")]
    if egor.keys() != nikita.keys():
        raise ValueError("В экспортах Label Studio разные sample_id")
    for sid in sorted(egor):
        left, right = egor[sid]["data"], nikita[sid]["data"]
        if any(left[k] != right[k] for k in ("text", "source_review_id", "source_product_id")):
            raise ValueError(f"Разные отзывы для {sid}")
        yield {
            "id": sid, "text": left["text"], "product": left["source_product_id"],
            "egor": answer(egor[sid]), "nikita": answer(nikita[sid]),
        }


def read_pool():
    excluded = {normalize(row["text"]) for row in annotations()}
    with (REVIEWS / "synthetic_reviews_mix.csv").open(encoding="utf-8-sig", newline="") as src:
        excluded.update(normalize(row["text"]) for row in csv.DictReader(src))

    pool = {}
    with RAW.open(encoding="utf-8-sig", newline="") as src:
        for i, row in enumerate(csv.DictReader(src, delimiter="\t"), 1):
            text = row["review"].strip()
            key = normalize(text)
            if not key or key in excluded:
                continue
            label = row["sentiment"].replace("neautral", "neutral")
            if label not in LABELS:
                raise ValueError(f"Неизвестная метка в строке R{i}")
            if key in pool and pool[key][2] != label:
                # При конфликте исключаем все копии, включая следующие в файле.
                excluded.add(key)
                del pool[key]
            else:
                pool.setdefault(key, (f"R{i}", text, label))
    return pool


def draw(pool, counts, seed):
    rng = random.Random(seed)
    selected = []
    for label, count in zip(LABELS, counts, strict=True):
        candidates = [row for row in pool.values() if row[2] == label]
        selected.extend(rng.sample(candidates, count))
    rng.shuffle(selected)
    return selected


def prepare(check=False):
    pool = read_pool()
    real = draw(pool, (333, 334, 333), seed=822)
    for _, text, _ in real:
        del pool[normalize(text)]
    holdout = draw(pool, (200, 200, 200), seed=20261212)

    for name, rows in (("real.csv", real), ("holdout.csv", holdout)):
        path = REVIEWS / name
        expected = [("id", "text", "label"), *rows]
        if check:
            with path.open(encoding="utf-8-sig", newline="") as src:
                if list(map(tuple, csv.reader(src))) != expected:
                    raise ValueError(f"Не совпала выборка {path}")
        else:
            with path.open("w", encoding="utf-8", newline="") as dest:
                csv.writer(dest, lineterminator="\n").writerows(expected)
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Сверить выборки без перезаписи")
    prepare(parser.parse_args().check)
