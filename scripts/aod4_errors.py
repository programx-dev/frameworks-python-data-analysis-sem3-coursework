"""Анализ ошибок детектора AOD-4 на 600 исходных тестовых фотографиях.

Прогнозы можно получить из локальных весов или передать в predictions.json.
Формат JSON: {"frames": {"R00001": [[0, 0.5, 0.5, 0.2, 0.1, 0.8]], "R00002": [] ...}}.
Для каждого ID из final_eval.txt нужен список прогнозов, даже если он пуст.
Поля строки соответствуют YOLO с уверенностью в конце: класс (0 Bird, 1 Drone),
центр x, центр y, ширина, высота в долях кадра, уверенность от 0 до 1.

По умолчанию отбираем прогнозы с уверенностью от 0,10. Сначала сопоставляем
предсказания с объектами своего класса в порядке убывания уверенности. Берём
свободную рамку с наибольшим IoU от 0,50. Затем проверяем оставшиеся пары
разных классов с тем же порогом. Ошибка класса даёт один FP и один FN.
Результат при фиксированных порогах отличается от mAP, усреднённой по порогам.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Bird", "Drone", "Background")
SIZES = ("<0.25%", "0.25–1%", "≥1%")


@dataclass(frozen=True)
class Box:
    label: int
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0

    @property
    def size(self):
        area = self.w * self.h
        return SIZES[0] if area < 0.0025 else SIZES[1] if area < 0.01 else SIZES[2]

    def iou(self, other):
        dx = min(self.w, other.w, (self.w + other.w) / 2 - abs(self.x - other.x))
        dy = min(self.h, other.h, (self.h + other.h) / 2 - abs(self.y - other.y))
        overlap = max(dx, 0) * max(dy, 0)
        return overlap / (self.w * self.h + other.w * other.h - overlap)


def parse_box(row, key, *, predicted=False):
    if not isinstance(row, list) or len(row) != 5 + int(predicted):
        raise ValueError(f"{key}: неверное число полей рамки {row}")
    try:
        cls, x, y, w, h, score = map(float, row if predicted else [*row, 1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key}: неверная рамка {row}") from exc
    if not (cls in (0, 1) and 0 <= score <= 1 and 0 < w <= 1 and 0 < h <= 1
            and w/2 - 1e-6 <= x <= 1 - w/2 + 1e-6 and h/2 - 1e-6 <= y <= 1 - h/2 + 1e-6):
        raise ValueError(f"{key}: неверный класс, геометрия или уверенность {row}")
    return Box(int(cls), x, y, w, h, score)


def read_test(ready):
    ids = (ready / "lists/final_eval.txt").read_text(encoding="utf-8-sig").splitlines()
    with (ready / "real_split.csv").open(encoding="utf-8-sig", newline="") as src:
        test = [r["id"] for r in csv.DictReader(src) if r["fold"] == "0"]
    if len(set(ids)) != 600 or not len(ids) == len(test) == 600 or set(test) != set(ids):
        raise ValueError("Ожидалось 600 разных ID из нулевого фолда real_split.csv")
    truth = {}
    for key in ids:
        if not re.fullmatch(r"R[0-9]+", key):
            raise ValueError(f"Недопустимый ID {key}")
        lines = (ready / "labels" / f"{key}.txt").read_text(encoding="utf-8-sig").splitlines()
        truth[key] = [parse_box(row.split(), key) for row in lines if row.strip()]
        if not truth[key]:
            raise ValueError(f"{key}: на тестовом кадре AOD-4 нет эталонной разметки")
    return truth


def predict(args, ids):
    if args.weights.suffix != ".pt" or not args.weights.is_file():
        raise ValueError("Нужен локальный файл весов .pt")
    paths = [args.ready / "images" / f"{key}.jpg" for key in ids]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    import ultralytics

    model = ultralytics.YOLO(str(args.weights))
    if [name.lower() for _, name in sorted(model.names.items())] != ["bird", "drone"]:
        raise ValueError(f"Проверьте порядок классов модели {model.names}")
    frames = {}
    for i in range(0, len(paths), 8):
        batch = paths[i:i + 8]
        results = model.predict(
            source=[str(p) for p in batch], imgsz=args.imgsz, rect=False, device=args.device,
            conf=args.conf, iou=0.70, augment=False, save=False, verbose=False,
        )
        for path, result in zip(batch, results, strict=True):
            if Path(result.path).stem != path.stem:
                raise ValueError(f"Неверный ID результата для {path}")
            boxes = result.boxes.cpu()
            frames[path.stem] = [
                [int(cls), *box, conf] for cls, box, conf in
                zip(boxes.cls.tolist(), boxes.xywhn.tolist(), boxes.conf.tolist(), strict=True)
            ]
    return {"frames": frames, "settings": {
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "imgsz": args.imgsz, "rect": False, "min_conf": args.conf, "iou_predict": 0.70,
        "device": args.device, "ultralytics": ultralytics.__version__,
    }}


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Повтор ключа в JSON: {key}")
        result[key] = value
    return result


def read_predictions(args, truth):
    if args.predictions:
        raw = json.loads(args.predictions.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    else:
        raw = predict(args, list(truth))
    if not isinstance(raw, dict) or not isinstance(raw.get("frames"), dict):
        raise ValueError("Нужен объект JSON с полем frames")
    frames = raw["frames"]
    missing = truth.keys() - frames.keys()
    extra = frames.keys() - truth.keys()
    if missing or extra:
        raise ValueError(f"Не хватает прогнозов для {len(missing)} кадров, посторонних ID: {len(extra)}")
    digest = hashlib.sha256()
    for key in sorted(truth):
        digest.update(f"{key} {truth[key]}\n".encode())
    fingerprint = digest.hexdigest()
    if raw.get("labels_sha256", fingerprint) != fingerprint:
        raise ValueError("Тестовая разметка изменилась с момента получения прогнозов")
    raw["labels_sha256"] = fingerprint
    settings = raw.get("settings", {})
    if not isinstance(settings, dict) or not 0 <= float(settings.get("min_conf", 0)) <= args.conf:
        raise ValueError("Порог выгрузки выше запрошенного. Повторите оценку по весам.")
    estimates = {}
    for key, rows in frames.items():
        if not isinstance(rows, list):
            raise ValueError(f"{key}: ожидается список прогнозов, при отсутствии объектов укажите []")
        boxes = [parse_box(row, key, predicted=True) for row in rows]
        estimates[key] = sorted((b for b in boxes if b.score >= args.conf),
                                key=lambda b: b.score, reverse=True)
    return raw, estimates


def match(truth, predicted, threshold):
    """Каждый эталон и каждый прогноз участвуют ровно в одной строке отчёта."""
    used_truth, used_pred = set(), set()
    for same_class in (True, False):
        for j, p in enumerate(predicted):
            if j in used_pred:
                continue
            candidates = [(p.iou(t), i) for i, t in enumerate(truth)
                          if i not in used_truth and (p.label == t.label) == same_class]
            if not candidates:
                continue
            overlap, i = max(candidates)
            if overlap >= threshold:
                used_truth.add(i)
                used_pred.add(j)
                yield "TP" if same_class else "wrong_class", truth[i], p, overlap
    for i, t in enumerate(truth):
        if i not in used_truth:
            yield "FN", t, None, None
    for j, p in enumerate(predicted):
        if j not in used_pred:
            yield "FP", None, p, None


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def analyze(truth, predicted, threshold):
    matrix = [[0] * 3 for _ in range(3)]
    sizes, found = Counter(), Counter()
    details = []
    for key, boxes in truth.items():
        for outcome, t, p, overlap in match(boxes, predicted[key], threshold):
            actual = t.label if t else 2
            guessed = p.label if p else 2
            matrix[actual][guessed] += 1
            if t:
                sizes[actual, t.size] += 1
                found[actual, t.size] += int(outcome == "TP")
            details.append({
                "id": key, "outcome": outcome, "actual": LABELS[actual],
                "predicted": LABELS[guessed], "confidence": p.score if p else None,
                "iou": overlap, "size": t.size if t else None,
                **{f"{name}_{attr}": getattr(box, attr, None)
                   for name, box in (("gt", t), ("pred", p)) for attr in ("x", "y", "w", "h")},
            })

    metrics, by_size = [], []
    for i, label in enumerate(LABELS[:2]):
        tp = matrix[i][i]
        fp = sum(row[i] for row in matrix) - tp
        fn = sum(matrix[i]) - tp
        metrics.append({
            "class": label, "support": tp + fn, "TP": tp, "FP": fp, "FN": fn,
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "F1": ratio(2 * tp, 2 * tp + fp + fn),
        })
        for size in SIZES:
            n, correct = sizes[i, size], found[i, size]
            by_size.append({"class": label, "size": size, "support": n, "TP": correct,
                            "FN": n - correct, "recall": ratio(correct, n)})
    confusion = [{"actual": label, **dict(zip(LABELS, row))} for label, row in zip(LABELS, matrix)]
    return {"metrics": metrics, "confusion": confusion, "recall_by_size": by_size, "detections": details}


def plot(tables, args):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(11, 4.5), layout="constrained")
    left, right = fig.subplots(1, 2)
    counts = [[row[k] for k in LABELS] for row in tables["confusion"]]
    image = left.imshow(counts, cmap="Blues", vmin=0)
    for i, row in enumerate(counts):
        for j, count in enumerate(row):
            left.text(j, i, count if (i, j) != (2, 2) else "–", ha="center", va="center",
                      color="white" if image.norm(count) > 0.6 else "black")
    left.set(xticks=range(3), xticklabels=["Птица", "Дрон", "Пропуск"],
             yticks=range(3), yticklabels=["Птица", "Дрон", "Лишняя рамка"],
             xlabel="Прогноз", ylabel="Эталон", title="Число объектов и ошибок")
    for idx, (name, color) in enumerate([("Птицы", "#226787"), ("Дроны", "#B24C2B")]):
        rows = [r for r in tables["recall_by_size"] if r["class"] == LABELS[idx]]
        pos = [i + (idx - 0.5) * 0.38 for i in range(len(rows))]
        bars = right.bar(pos, [r["recall"] or 0 for r in rows], width=0.36, label=name, color=color)
        right.bar_label(bars, [f"{r['TP']}/{r['support']}" if r["support"] else "нет данных"
                               for r in rows], padding=3, fontsize=9)
    right.set(xticks=range(3), xticklabels=SIZES, ylim=(0, 1.22), xlabel="Доля площади кадра",
              title="Полнота по размеру эталонной рамки")
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.legend(loc="upper center", ncol=2, frameon=False)
    fig.suptitle(f"AOD-4   /   600 кадров     conf ≥ {args.conf:g}     IoU ≥ {args.iou:g}")
    fig.savefig(args.out / "errors.png", dpi=160)


def run(args):
    truth = read_test(args.ready)
    raw, predictions = read_predictions(args, truth)
    tables = analyze(truth, predictions, args.iou)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.weights:
        (args.out / "predictions.json").write_text(json.dumps(raw), encoding="utf-8")
    info = {"test_size": len(truth), "labels_sha256": raw["labels_sha256"],
            "confidence": args.conf, "iou": args.iou, "settings": raw.get("settings", {}),
            "area_bounds": [0.0025, 0.01], "size_intervals": "[0, 0.0025), [0.0025, 0.01), [0.01, 1]"}
    (args.out / "evaluation.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    plot(tables, args)
    for row in tables["metrics"]:
        print(row)
    print(f"Готово: {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path, help="Доверенные итоговые веса last.pt")
    source.add_argument("--predictions", type=Path, help="Сохранённые прогнозы на всех 600 кадрах")
    parser.add_argument("--imgsz", type=int, help="Размер входа модели (320 для YOLO26n, 160 для YOLO11n)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ready", type=Path, default=ROOT / "aod_ready")
    parser.add_argument("--out", type=Path, required=True, help="Папка результатов одного варианта модели")
    parser.add_argument("--conf", type=float, default=0.10, help="Порог уверенности (0.10)")
    parser.add_argument("--iou", type=float, default=0.50, help="Порог IoU для сопоставления (0.50)")
    args = parser.parse_args()
    if args.weights and (not args.imgsz or args.imgsz <= 0):
        parser.error("Для весов задайте --imgsz, совпадающий с размером входа при обучении")
    if not (0 <= args.conf <= 1 and 0 < args.iou <= 1):
        parser.error("Пороги должны лежать в [0, 1], IoU должен быть больше нуля")
    try:
        run(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
