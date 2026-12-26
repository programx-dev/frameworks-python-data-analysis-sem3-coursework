"""Сравнение изображений и рамок AOD-4 без запуска детектора."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter, ScalarFormatter
from PIL import Image


SOURCES = {"R": "AOD-4", "H": "Ручная партия", "S": "Синтетика"}
LABELS = {"bird": "Птица", "drone": "Дрон"}
COLORS = {"bird": "#59f4db", "drone": "#ffbb42"}
SIDE = 320
BINS = 8


def _read_frame(ready, key):
    boxes = np.loadtxt(ready / "labels" / f"{key}.txt", ndmin=2)
    if not len(boxes) or boxes.shape[1] != 5 or not np.isfinite(boxes).all():
        raise ValueError(f"{key} — некорректная запись YOLO")
    center, size = boxes[:, 1:3], boxes[:, 3:5]
    if (not np.isin(boxes[:, 0], [0, 1]).all() or (size <= 0).any()
            or (center - size / 2 < -1e-8).any() or (center + size / 2 > 1 + 1e-8).any()):
        raise ValueError(f"{key} — проверьте класс и границы рамок")
    with Image.open(ready / "images" / f"{key}.jpg") as image:
        if key.startswith("S") and (len(boxes) != 1 or image.size != (SIDE, SIDE)):
            raise ValueError(f"{key} — ожидается сцена 320 × 320 с одной рамкой")
        # Приводим только копию для фотометрии. Координаты остаются исходными.
        gray = np.asarray(image.convert("L").resize((SIDE, SIDE), Image.Resampling.BILINEAR))
    return gray.mean(), gray.std(), boxes


def _area_stats(data):
    q25, median, q75 = data.area_pct.quantile([0.25, 0.5, 0.75])
    return dict(area_q25_pct=q25, area_median_pct=median, area_q75_pct=q75,
                small_pct=100 * data.area_pct.lt(1).mean())


def _variants(parts):
    return {
        **parts,
        "small_R_H": parts["small_R"] + parts["H"],
        "small_R_S": parts["small_R"] + parts["small_S"],
        "small_R_H_S": parts["small_R"] + parts["H"] + parts["small_S"],
        "full_R": parts["R"],
        "full_R_S": parts["R"] + parts["S"],
    }


def _profiles(variants, frames, boxes):
    images, objects = [], []
    for name, ids in variants.items():
        view = frames.loc[ids]
        data = boxes.loc[ids]
        counts = data.label.value_counts()
        images.append(dict(
            variant=name, frames=len(ids), boxes=len(data), birds=counts.get("bird", 0),
            drones=counts.get("drone", 0), drone_pct=100 * counts.get("drone", 0) / len(data),
            boxes_per_frame=len(data) / len(ids), **_area_stats(data),
            brightness=view.brightness.mean(), contrast=view.contrast.mean(),
        ))
        for label, group in data.groupby("label"):
            objects.append(dict(variant=name, label=label, frames=group.index.nunique(),
                                boxes=len(group), **_area_stats(group)))
    return pd.DataFrame(images), pd.DataFrame(objects)


def _save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def _distributions(parts, frames, boxes, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for key, color in zip(SOURCES, ["#19598a", "#b65120", "#0c825d"]):
        ids = parts[key]
        for ax, series in zip(axes, [boxes.loc[ids].area_pct, frames.loc[ids].brightness,
                                      frames.loc[ids].contrast]):
            x = np.sort(series)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", linewidth=2,
                    color=color, label=f"{key} · {SOURCES[key]}")
    axes[0].set(xscale="log", xlabel="Площадь рамки, % кадра", ylabel="Накопленная доля")
    axes[0].axvline(1, color="#586270", ls=":", lw=1.5)
    axes[0].xaxis.set_major_formatter(ScalarFormatter())
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(xlim=(0, 255), xlabel="Средняя яркость кадра")
    axes[2].set(xlabel="Контраст кадра (СКО яркости)")
    for ax, title in zip(axes, ["Размер объектов", "Яркость", "Контраст"]):
        ax.set(title=title, ylim=(0, 1.03))
        ax.grid(alpha=0.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    _save(fig, out / "image_profile.png")


def _area_shift(variants, boxes, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharex=True, sharey=True, layout="constrained")
    for ax, series, title in zip(axes, ["small", "full"], ["Малая серия", "Полная серия"]):
        ax.axvline(1, color="#586270", ls=":", lw=1.5)
        for suffix, color, style in [("R", "#19598a", "-"), ("R_H", "#b65120", "--"),
                                     ("R_S", "#0c825d", "-"), ("R_H_S", "#815198", "--")]:
            key = f"{series}_{suffix}"
            if key not in variants:
                continue
            area = np.sort(boxes.loc[variants[key]].area_pct)
            rate = f"{100 * (area < 1).mean():.1f}".replace(".", ",")
            ax.step(area, np.arange(1, len(area) + 1) / len(area), where="post", lw=2,
                    color=color, ls=style, label=f"{suffix.replace('_', '+')}   {rate} %")
        ax.set(title=title, xscale="log", xlabel="Площадь рамки, % кадра", ylim=(0, 1.03))
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right", title="Рамки меньше 1 % кадра", fontsize=9, title_fontsize=9)
    axes[0].set_ylabel("Накопленная доля рамок")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].xaxis.set_major_formatter(ScalarFormatter())
    fig.suptitle("Размер объектов до и после пополнения", fontweight="bold")
    _save(fig, out / "area_shift.png")


def _centers(parts, boxes, out):
    rows = []
    panels = {}
    for source in SOURCES:
        data = boxes.loc[parts[source]]
        for label in LABELS:
            subset = data[data.label == label]
            counts, _, _ = np.histogram2d(subset.y, subset.x, bins=BINS, range=((0, 1), (0, 1)))
            shares = counts * 100 / max(1, len(subset))
            panels[source, label] = shares, len(subset)
            for y, x in np.ndindex(counts.shape):
                rows.append((source, label, x, y, int(counts[y, x]), shares[y, x]))
    density = pd.DataFrame(rows, columns=["source", "label", "x_bin", "y_bin", "boxes", "share_pct"])
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=density.share_pct.max())
    for i, label in enumerate(LABELS):
        for j, source in enumerate(SOURCES):
            ax = axes[i, j]
            shares, n = panels[source, label]
            img = ax.imshow(shares, cmap="Blues", norm=norm, origin="upper", interpolation="nearest")
            ax.set(xticks=[], yticks=[], title=f"{SOURCES[source]} (n = {n})")
            if j == 0:
                ax.set_ylabel(LABELS[label], fontsize=12)
    fig.suptitle(f"Положение центра рамки в кадре · сетка {BINS} × {BINS}", fontweight="bold")
    fig.colorbar(img, ax=axes, label="Доля рамок данного источника и класса, %", shrink=0.9)
    _save(fig, out / "center_density.png")
    return density


def _photo(ax, ready, key, boxes):
    with Image.open(ready / "images" / f"{key}.jpg") as source:
        image = source.convert("RGB")
    ax.imshow(image, extent=(0, 1, 1, 0))
    for row in boxes.loc[[key]].itertuples():
        patch = Rectangle((row.x - row.w / 2, row.y - row.h / 2), row.w, row.h,
                          edgecolor=COLORS[row.label], fill=False, lw=1.5)
        patch.set_path_effects([patheffects.withStroke(linewidth=3, foreground="black")])
        ax.add_patch(patch)
    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(1, 0))
    return image


def _examples(ready, parts, frames, boxes, parents, out):
    # Это особенности обучающих данных. Прогнозы детектора здесь не используются.
    real = boxes.loc[parts["R"]]
    single = real[~real.index.duplicated(keep=False)]
    scenes = boxes.loc[parts["S"]]
    hard, axes = plt.subplots(2, 3, figsize=(11, 7.6), layout="constrained")
    pairs, panel = plt.subplots(2, 3, figsize=(11, 7.6), layout="constrained")
    rows = []
    for i, (label, caption) in enumerate(LABELS.items()):
        candidates = single[single.label == label]
        tiny = candidates.area_pct.idxmin()
        flat = frames.loc[candidates.index.drop(tiny)].contrast.idxmin()
        crowd = real[real.label == label].index.value_counts().idxmax()
        for j, (kind, key, detail) in enumerate([
            ("small", tiny, f"Площадь {single.at[tiny, 'area_pct']:.3f} %"),
            ("contrast", flat, f"Контраст {frames.at[flat, 'contrast']:.1f}"),
            ("crowded", crowd, f"Рамок в кадре {len(real.loc[[crowd]])}"),
        ]):
            ax = axes[i, j]
            _photo(ax, ready, key, boxes)
            ax.set_title(f"{detail.replace('.', ',')} · {key}", fontsize=11)
            if j == 0:
                ax.set_ylabel(caption, fontsize=12)
            area = real.loc[[key]].query("label == @label").area_pct.min()
            rows.append((kind, key, "", label, area))

        # Для пары выбираем кадр с одной рамкой, различимой на обоих изображениях.
        subset = scenes[(scenes.label == label) & scenes.index.isin(
            parents[parents.isin(candidates.index)].index)]
        original_area = parents.loc[subset.index].map(candidates.area_pct)
        child = np.minimum(original_area, subset.area_pct).idxmax()
        parent = parents[child]
        source = _photo(panel[i, 0], ready, parent, boxes)
        panel[i, 0].set_ylabel(caption, fontsize=12)
        panel[i, 0].set_title(f"Источник · {parent}")
        box = single.loc[parent]
        w, h = source.size
        crop = source.crop((int((box.x - box.w / 2) * w), int((box.y - box.h / 2) * h),
                            int(np.ceil((box.x + box.w / 2) * w)), int(np.ceil((box.y + box.h / 2) * h))))
        panel[i, 1].imshow(crop)
        panel[i, 1].set(xticks=[], yticks=[], title="Область внутри рамки")
        _photo(panel[i, 2], ready, child, boxes)
        panel[i, 2].set_title(f"Сцена · {child}")
        rows.append(("scene", child, parent, label, scenes.at[child, "area_pct"]))
    hard.suptitle("Обучающие кадры AOD-4 с разметкой", fontweight="bold")
    pairs.suptitle("Перенос объекта на новый фон", fontweight="bold")
    _save(hard, out / "hard_examples.png")
    _save(pairs, out / "scene_pairs.png")
    return pd.DataFrame(rows, columns=["kind", "id", "parent", "label", "area_pct"])


def analyze(ready: Path, out: Path) -> dict[str, pd.DataFrame]:
    """Сохранить PNG и CSV по итоговым обучающим спискам и вернуть таблицы.

    Площадь и доли приводятся в процентах. Малой считается рамка площадью
    меньше 1 % кадра. Для яркости и контраста считаются среднее и СКО
    пикселей серого изображения 320 × 320, затем среднее по кадрам.
    Нумерация ячеек карты начинается с нуля в левом верхнем углу.
    В examples для группового снимка указана минимальная площадь рамки класса.
    """
    ready, out = Path(ready), Path(out)
    parts = {}
    for role in ["R", "H", "S", "small_R", "small_S", "eval"]:
        path = ready / "lists" / f"final_{role}.txt"
        ids = path.read_text(encoding="utf-8").splitlines()
        if not ids or len(ids) != len(set(ids)) or any(not k.replace("_", "").isalnum() for k in ids):
            raise ValueError(f"Проверьте список {path}")
        parts[role] = ids
    test = set(parts.pop("eval"))
    keys = list(dict.fromkeys(key for ids in parts.values() for key in ids))
    if not test.isdisjoint(keys) or not set(parts["small_R"]) <= set(parts["R"]):
        raise ValueError("Проверьте разбиение исходных кадров")
    parents = pd.read_csv(ready / "synthetic.csv", index_col="id").parent
    for prefix in ("", "small_"):
        if not set(parents.loc[parts[prefix + "S"]]) <= set(parts[prefix + "R"]):
            raise ValueError("Источник сцены отсутствует в обучающей выборке")

    stats, records = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key, (brightness, contrast, boxes) in zip(keys, pool.map(lambda k: _read_frame(ready, k), keys)):
            stats.append((key, brightness, contrast))
            records.extend((key, *row) for row in boxes)
    frames = pd.DataFrame(stats, columns=["id", "brightness", "contrast"]).set_index("id")
    boxes = pd.DataFrame(records, columns=["id", "label", "x", "y", "w", "h"]).set_index("id")
    boxes["label"] = boxes.label.map(dict(enumerate(LABELS)))
    boxes["area_pct"] = boxes.w * boxes.h * 100
    out.mkdir(parents=True, exist_ok=True)
    variants = _variants(parts)
    images, objects = _profiles(variants, frames, boxes)
    _distributions(parts, frames, boxes, out)
    _area_shift(variants, boxes, out)
    tables = {"image_profile": images, "object_profile": objects,
              "center_density": _centers(parts, boxes, out),
              "examples": _examples(ready, parts, frames, boxes, parents, out)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return tables
