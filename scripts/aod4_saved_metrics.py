"""Прочитать результаты AOD-4 из сохранённых выводов Jupyter без запуска обучения.

load_saved_metrics() возвращает сводку, отдельные запуски и параметры моделей.
Значения mAP, precision и recall даны в долях, *_drop_pp в процентных пунктах.
Сводка хранит шесть знаков после запятой, отдельные запуски только четыре.
"""

import ast
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_REVISION = "e54839eac4d14f6252e3686908cc5f147ba2a085"
FILES = {"YOLO11n": "02_AOD4_Training.ipynb", "YOLO26n": "02b_AOD4_YOLO26.ipynb"}
SMALL = {"small_R": 200, "small_R_H": 297, "small_R_S": 297, "small_R_H_S": 394}
METRICS = ["map50_95", "map50", "precision", "recall"]
NOISE = ["dark", "blur"]
SIZES = ["train_size", "eval_size", "batches"]


def _tables(cells):
    """Взять полные HTML-таблицы pandas даже при сокращённом text/plain."""
    tables = {}
    for cell in cells:
        for output in cell.get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", []))
            if "<table" not in html:
                continue
            table = ElementTree.fromstring(html[html.index("<table"):html.index("</table>") + 8])
            header = [item.text for item in table.find("thead/tr")][1:]
            if "map50_95" not in header:
                continue
            if "tag" in header:
                name = "runs"
            elif "ci_low" in header:
                name = "summary"
                header.insert(0, table.findtext("thead/tr[2]/th"))
            else:
                continue  # В 02b дополнительно выведены разности с исходной моделью.
            if name in tables:
                raise ValueError(f"Две таблицы {name}, проверьте вывод ноутбука")
            rows = [[item.text for item in row] for row in table.findall("tbody/tr")]
            if name == "runs":
                rows = [row[1:] for row in rows]  # Без порядкового номера строки.
            frame = pd.DataFrame(rows, columns=header)
            for col in frame.columns.difference(["variant", "tag"]):
                frame[col] = pd.to_numeric(frame[col].replace({"None": None, "NaN": None}))
            tables[name] = frame
    if tables.keys() != {"runs", "summary"}:
        raise ValueError("Нужны сохранённые таблицы всех запусков и итоговая сводка")
    return tables["runs"], tables["summary"]


def _parameters(cells):
    # Читаем только константы и именованные аргументы. Код ячеек не исполняется.
    config = {}
    fields = {"RUN_ID", "ARCH", "EPOCHS", "SIZE", "BATCH", "SEED", "DEVICE", "PILOT"}
    calls = {"set_num_threads": "threads", "enhance": "brightness", "GaussianBlur": "blur_radius"}
    for cell in cells:
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
                continue
            key, value = node.targets[0].id, node.value
            if key in fields:
                if key == "EPOCHS" and isinstance(value, ast.IfExp) and ast.unparse(value.test) == "PILOT":
                    value = value.orelse  # Разрешена только полная серия.
                config[key] = ast.literal_eval(value)
            elif key == "params":
                for kw in value.keywords:
                    if kw.arg in {"optimizer", "lr0", "momentum", "weight_decay", "pretrained", "deterministic"}:
                        config[kw.arg] = ast.literal_eval(kw.value)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in calls:
                config[calls[node.func.attr]] = ast.literal_eval(node.args[0])
    if config["PILOT"] is not False:
        raise ValueError("Пробный запуск не заменяет полную серию")
    keys = ("RUN_ID ARCH EPOCHS SIZE BATCH optimizer lr0 momentum weight_decay SEED DEVICE "
            "threads pretrained deterministic brightness blur_radius").split()
    return {("imgsz" if k == "SIZE" else k.lower()): config[k] for k in keys}


def _verify(model, runs, summary, params):
    sizes = SMALL.copy()
    if model == "YOLO11n":
        sizes.update(full_R=2400, full_R_S=5400)
    if params["arch"] != model.lower() + ".yaml":
        raise ValueError(f"{model}: другая архитектура в настройках")
    tags = ["fold1", "fold2", "fold3", "fold4", "fold5", "final"]
    expected = pd.MultiIndex.from_product([tags, list(sizes)])
    observed = pd.MultiIndex.from_frame(runs[["tag", "variant"]])
    if not observed.is_unique or not observed.sort_values().equals(expected.sort_values()):
        raise ValueError(f"{model}: неполный или повторяющийся набор запусков")
    if not summary.index.is_unique or set(summary.index) != set(sizes) or not summary["count"].eq(5).all():
        raise ValueError(f"{model}: неверный состав сводки")
    final = runs.tag == "final"
    train_size = runs.variant.map(sizes) - 480 * (~final & runs.variant.str.startswith("full_"))
    batches = np.ceil(train_size / params["batch"]) * params["epochs"]
    if not (runs.train_size.eq(train_size) & runs.eval_size.eq(np.where(final, 600, 480))
            & runs.batches.eq(batches)).all():
        raise ValueError(f"{model}: расходятся размеры выборок или число пакетов")
    if not runs[NOISE].notna().eq(final, axis=0).all().all():
        raise ValueError(f"{model}: искажения должны проверяться только на тесте")
    for data in (runs[METRICS], runs.loc[final, NOISE], summary[METRICS + NOISE]):
        if not (data.ge(0) & data.le(1)).all().all():
            raise ValueError(f"{model}: пропущена метрика или значение вне диапазона")
    if not np.isfinite(summary.to_numpy(dtype=float)).all() or not (runs[["seconds", "peak_process_MiB"]] > 0).all().all():
        raise ValueError(f"{model}: проверьте числовые значения сводки и затраты")

    def compare(cols, calculated, tolerance):
        stored = summary[cols]
        if not np.allclose(stored, calculated.loc[stored.index], rtol=0, atol=tolerance):
            raise ValueError(f"{model}: в сводке расходятся значения {cols}")

    # Половина последнего знака в запусках и сводке. При сверке SD учитываем
    # деление на n-1, при сверке снижения в п. п. учитываем обе округлённые mAP.
    tol = 0.00005 + 0.0000006
    cv = runs[~final].groupby("variant").map50_95
    compare("mean", cv.mean(), tol)
    compare("std", cv.std(), tol * np.sqrt(5 / 4))
    margin = t.ppf(0.975, df=4) * summary["std"] / np.sqrt(5)
    compare("ci_low", summary["mean"] - margin, 2e-6)
    compare("ci_high", summary["mean"] + margin, 2e-6)
    compare(METRICS + NOISE, runs[final].set_index("variant")[METRICS + NOISE], tol)
    for mode in NOISE:
        compare(mode + "_drop_pp", 100 * (summary.map50_95 - summary[mode]), 0.000102)
    grouped = runs.groupby("variant")
    compare("total_minutes", grouped.seconds.sum() / 60, 6e-6)
    compare("peak_process_MiB", grouped.peak_process_MiB.max(), tol)


def load_saved_metrics(notebooks=None):
    """Вернуть три DataFrame с исходной точностью таблиц в порядке вариантов обучения."""
    summaries, runs_by_model, parameters = [], [], []
    for model, filename in FILES.items():
        if notebooks is None:
            snapshot = f"{HISTORICAL_REVISION}:notebooks/aod4/previous/{filename}"
            content = subprocess.check_output(["git", "show", snapshot], cwd=ROOT)
        else:
            content = (Path(notebooks) / filename).read_bytes()
        notebook = json.loads(content)
        cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        if any(o["output_type"] == "error" for c in cells for o in c.get("outputs", [])):
            raise ValueError(f"{filename}: сохранена ошибка выполнения")
        runs, summary = _tables(cells)
        params = _parameters(cells)
        summary = summary.set_index("variant")
        _verify(model, runs, summary, params)
        final = runs[runs.tag == "final"].set_index("variant")[SIZES]
        combined = final.join(summary).reset_index()
        combined.insert(0, "model", model)
        runs.insert(0, "model", model)
        summaries.append(combined)
        runs_by_model.append(runs)
        parameters.append({"model": model, **params})
    return (pd.concat(summaries, ignore_index=True), pd.concat(runs_by_model, ignore_index=True),
            pd.DataFrame(parameters))


if __name__ == "__main__":
    summary, runs, params = load_saved_metrics()
    print(f"Проверено запусков: {len(runs)}. Итоговых моделей: {len(summary)}.")
    print(params.to_string(index=False))
    print(summary.to_string(index=False))
