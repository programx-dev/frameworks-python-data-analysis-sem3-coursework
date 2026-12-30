"""Собрать Excel из анализа AOD-4 и сохранённых таблиц обучения. Модели не запускаются."""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook

if __package__:
    from .aod4_saved_metrics import HISTORICAL_REVISION, load_saved_metrics
    from .workbook import sheet
else:
    from aod4_saved_metrics import HISTORICAL_REVISION, load_saved_metrics
    from workbook import sheet


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "aod_runs/analysis"
BOOK = ROOT / "docs/AOD4.xlsx"
NUM = "#,##0"
PCT = "0.00%"
POINTS = '+0.00;-0.00;0.00'
AREA = '0.000"%"'
SHARE = '0.00"%"'
VARIANT = ("variant", "Выборка", 21, None)
MODEL = ("model", "Модель", 15, None)
CLASS = ("label", "Класс", 15, None)
FRAMES = ("frames", "Кадров", 13, NUM)
BOXES = ("boxes", "Рамок", 13, NUM)
QUALITY = [("map50_95", "mAP@50–95", 16, PCT), ("map50", "mAP@50", 14, PCT),
           ("precision", "Точность", 14, PCT), ("recall", "Полнота", 14, PCT)]
AREAS = [("area_q25_pct", "25-й процентиль", 19, AREA),
         ("area_median_pct", "Медиана", 16, AREA),
         ("area_q75_pct", "75-й процентиль", 19, AREA),
         ("small_pct", "Рамок меньше 1 %", 20, SHARE)]


def read(name):
    path = OUT / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Нет {path}. Исторический AOD4.xlsx воспроизводится из ревизии {HISTORICAL_REVISION}"
        )
    return pd.read_csv(path)


def verify(images, objects, centers, neighbors, scores):
    totals = images.set_index("variant")
    if not totals.index.is_unique:
        raise ValueError("Повтор выборки в image_profile.csv")
    by_label = objects.pivot(index="variant", columns="label", values="boxes").loc[totals.index]
    np.testing.assert_array_equal(by_label[["bird", "drone"]], totals[["birds", "drones"]])
    np.testing.assert_array_equal(totals.birds + totals.drones, totals.boxes)
    np.testing.assert_allclose(totals.drones / totals.boxes * 100, totals.drone_pct)
    np.testing.assert_array_equal(totals.loc[scores.variant, "frames"], scores.train_size)
    np.testing.assert_array_equal(totals.loc[neighbors.source, "frames"], neighbors.frames)
    np.testing.assert_array_equal(totals.loc[["R", "H", "S"], "frames"], [2400, 97, 3000])
    for name, sources in {"full_R_S": ["R", "S"], "small_R_H": ["small_R", "H"],
                          "small_R_S": ["small_R", "small_S"],
                          "small_R_H_S": ["small_R", "H", "small_S"]}.items():
        fields = ["frames", "boxes", "birds", "drones"]
        np.testing.assert_array_equal(totals.loc[name, fields], totals.loc[sources, fields].sum())
    grid = read("center_density")
    groups = ["source", "label"]
    np.testing.assert_allclose(grid.groupby(groups).share_pct.sum(), 100)
    central = grid.query("3 <= x_bin < 5 and 3 <= y_bin < 5").groupby(groups).share_pct.sum()
    np.testing.assert_allclose(central, centers.set_index(groups).loc[central.index, "central_pct"])
    fid = read("fid")
    np.testing.assert_array_equal(fid[["кадров A", "кадров B"]], [[2400, 2400], [480, 1920], [480, 1920]])
    if not (np.isfinite(fid.FID) & (fid.FID >= 0)).all():
        raise ValueError("Проверьте значения FID")


def build(dest=BOOK):
    images, objects = read("image_profile"), read("object_profile")
    centers, neighbors = read("center_share"), read("neighbors")
    scores, runs, params = load_saved_metrics()
    verify(images, objects, centers, neighbors, scores)
    labels = {"bird": "Птица", "drone": "Дрон"}
    book = Workbook()
    book.remove(book.active)
    book.properties.title = "AOD-4. Состав выборок, качество сцен и детекция"
    book.properties.creator = "AOD-4"
    add = partial(sheet, book, prefix="AOD")
    sources = "R — оригиналы, H — ручная партия, S — сцены. small — база из 200 кадров, full — из 2 400. Тестовые кадры в обучение не входят."
    images["bird_pct"] = 100 - images.drone_pct
    add("Выборки", "AOD-4   /   Обучающие выборки итогового разбиения", sources,
        images, [VARIANT, FRAMES, BOXES, ("birds", "Птиц", 12, NUM), ("drones", "Дронов", 12, NUM),
                 ("bird_pct", "Доля птиц", 15, SHARE), ("drone_pct", "Доля дронов", 16, SHARE),
                 ("boxes_per_frame", "Рамок на кадр", 17, "0.000")])
    add("Размеры", "Распределение площадей рамок", "Площадь каждой рамки указана в процентах от площади кадра.",
        images, [VARIANT, FRAMES, BOXES, *AREAS])
    objects.label = objects.label.map(labels)
    add("По классам", "Размеры птиц и дронов по выборкам",
        "Кадр с птицами и дронами учитывается в двух строках. Процентили рассчитаны по всем рамкам соответствующего класса.",
        objects, [VARIANT, CLASS, FRAMES, BOXES, *AREAS], fixed=2)
    scenes = read("scene_classes")
    np.testing.assert_array_equal(scenes["copy"], [1, 2])
    fields = ["frames", "birds", "drones"]
    np.testing.assert_array_equal(scenes[fields].sum(), images.set_index("variant").loc["S", fields])
    scenes["stage"] = ["По одной на исходник", "Повторные вставки"]
    rows = pd.concat([images.query("variant == 'R'").assign(stage="Исходные фото"),
                      scenes.assign(boxes=scenes.frames),
                      images.query("variant == 'S'").assign(stage="Все сцены")])
    add("Сцены", "Изменение баланса при переносе одного объекта с фотографии",
        "В первые 2 400 сцен вошло по одному объекту с каждого кадра. Затем с 600 кадров сделано ещё по одной вставке. На групповых фото выбиралась одна рамка.",
        rows, [("stage", "Группа", 29, None), FRAMES, BOXES, ("birds", "Птиц", 14, NUM),
               ("drones", "Дронов", 14, NUM), ("drone_pct", "Доля дронов", 18, SHARE)])
    add("Яркость", "Яркость и контраст кадров",
        "Копии в оттенках серого, 320 × 320. Для каждого кадра рассчитаны среднее и стандартное отклонение яркости, затем взяты средние по кадрам.",
        images, [VARIANT, FRAMES, ("brightness", "Яркость, 0–255", 25, "0.00"),
                 ("contrast", "Контраст, 0–255", 26, "0.00")])
    centers.label = centers.label.map(labels)
    centers = centers.rename(columns={"source": "variant"}).merge(
        objects, on=["variant", "label"], validate="1:1"
    )
    add("Центры", "Положение объектов на тепловых картах",
        "Центральная зона занимает 4 из 64 ячеек. Учитываются центры рамок с обеими координатами от 0,375 включительно до 0,625.",
        centers, [VARIANT, CLASS, FRAMES, BOXES, ("central_pct", "В центре кадра", 22, SHARE)])
    raw = read("raw_resolution").rename(columns={"класс": "label", "рамок": "boxes"})
    raw.label = raw.label.map(labels)
    add("Разрешение", "Мелкие объекты при изменении размера входа",
        "По всем 10 627 кадрам с птицами и дронами до отбора 3 000 кадров. Размеры рассчитаны по относительным координатам до округления.",
        raw, [CLASS, ("сторона кадра, пикс.", "Вход, пикс.", 16, NUM), BOXES,
              ("медиана короткой стороны, пикс.", "Медиана короткой стороны, пикс.", 26, "0.00"),
              ("короче 4 пикс., %", "Меньше 4 пикс.", 18, SHARE),
              ("короче 8 пикс., %", "Меньше 8 пикс.", 18, SHARE)])
    audit = read("annotations")
    add("Разметка", "Проверка 103 фотографий ручной партии",
        "Снимки 37–50 проверены вручную. Исключено шесть снимков. Для каждого кадра приведён минимум IoU по сопоставленным парам.",
        audit.assign(reason=audit.reason.fillna("–")),
        [("sample_id", "№", 9, NUM), ("file", "Файл", 25, None), ("n_egor", "Рамок I", 12, NUM),
         ("n_nikita", "Рамок II", 12, NUM), ("min_iou", "Мин. IoU", 13, "0.000"),
         ("status", "Результат", 32, None), ("reason", "Причина исключения", 29, None)])
    add("FID", "Сравнение по признакам Inception v3",
        "В первой строке взято по одной сцене на исходник. В двух нижних строках использованы одни и те же 480 кадров первого фолда.",
        read("fid"), [("сравнение", "Сравнение", 40, None), ("кадров A", "Кадров A", 15, NUM),
                      ("кадров B", "Кадров B", 15, NUM), ("FID", "FID", 17, "0.000")])
    add("Соседи", "Доля соседей из того же источника",
        "Для каждого из 5 497 кадров взяты десять ближайших соседей без самого кадра. Случайный выбор рассчитан среди остальных 5 496 кадров.",
        neighbors, [("source", "Источник", 16, None), FRAMES, ("random_pct", "Случайный выбор", 22, SHARE),
                    ("features_pct", "Inception, 2 048 признаков", 24, SHARE),
                    ("tsne_pct", "t-SNE, 2 координаты", 22, SHARE)])

    for model in ["YOLO26n", "YOLO11n"]:
        subset = scores.loc[scores.model == model].copy()
        base = subset.variant.str.split("_").str[0] + "_R"
        for col in ("mean", "map50_95"):
            subset[col + "_delta"] = (subset[col] - base.map(subset.set_index("variant")[col])) * 100
        add(model, f"{model}   /   Пять фолдов и 600 тестовых кадров",
            "Среднее и SD по фолдам для mAP@50–95. Изменения в п. п. относительно R той же серии. Остальные показатели относятся к итоговому тесту.",
            subset, [VARIANT, ("train_size", "Обучение", 13, NUM), ("batches", "Пакетов", 12, NUM),
                     ("mean", "Среднее", 14, PCT), ("std", "SD", 13, PCT),
                     ("mean_delta", "Δ фолды, п. п.", 15, POINTS), QUALITY[0],
                     ("map50_95_delta", "Δ тест, п. п.", 15, POINTS), *QUALITY[1:]])
    add("Искажения", "Изменение mAP@50–95 при искажении тестовых кадров",
        "Яркость уменьшена до 65 % исходной. Размытие по Гауссу с радиусом 1,5 пикселя применено отдельно. Положительная потеря означает снижение mAP.",
        scores, [MODEL, VARIANT, QUALITY[0], ("dark", "Затемнение", 17, PCT),
                 ("dark_drop_pp", "Потеря, п. п. (темнее)", 19, POINTS), ("blur", "Размытие", 16, PCT),
                 ("blur_drop_pp", "Потеря, п. п. (размытие)", 19, POINTS)], fixed=2)
    add("Фолды", "Результаты 60 сохранённых запусков",
        "Данные из выводов 02 и 02b, округлённые до четырёх знаков в долях. В сводных листах сохранена точность итоговых таблиц ноутбуков.",
        runs, [MODEL, VARIANT, ("tag", "Запуск", 13, None), ("train_size", "Обучение", 14, NUM),
               ("eval_size", "Проверка", 14, NUM), *QUALITY, ("seconds", "Время, с", 14, "0.00")], fixed=2)
    add("Разброс", "Сводка по пяти фолдам и затраты на обучение",
        "Для mAP@50–95 приведён ориентировочный 95%-й интервал среднего. Время дано за шесть запусков. RSS отражает накопленный максимум процесса.",
        scores, [MODEL, VARIANT, ("mean", "Среднее", 14, PCT), ("std", "SD", 13, PCT),
                 ("ci_low", "Нижняя граница", 16, PCT), ("ci_high", "Верхняя граница", 16, PCT),
                 ("total_minutes", "Время, мин", 16, "0.00"), ("peak_process_MiB", "Пик RSS, МиБ", 16, "0.0")], fixed=2)
    add("Параметры", "Настройки серий детекции",
        "Обучение с нуля на CPU. К начальному значению генератора на фолдах добавлялся номер фолда. Одновременно изменялось несколько настроек.",
        params, [MODEL, ("run_id", "Каталог", 17, None), ("imgsz", "Вход, пикс.", 14, NUM),
                 ("epochs", "Эпох", 10, NUM), ("batch", "Пакет", 11, NUM), ("optimizer", "Оптимизатор", 17, None),
                 ("lr0", "Шаг", 11, "0.000"), ("momentum", "Импульс", 13, "0.000"),
                 ("weight_decay", "Штраф", 12, "0.0000"), ("seed", "Seed", 11, NUM), ("threads", "Потоков", 12, NUM)])
    dest.parent.mkdir(parents=True, exist_ok=True)
    book.save(dest)
    saved = load_workbook(dest)
    for ws in saved:
        if len(ws.tables) != 1 or ws.max_row <= 4 or any(c.value is None for row in ws.iter_rows(min_row=4) for c in row):
            raise ValueError(f"Неполная таблица на листе {ws.title}")
    print(f"{dest.name} — {len(saved.sheetnames)} листов, проверено {len(runs)} запусков")


if __name__ == "__main__":
    build()
