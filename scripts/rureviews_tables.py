"""Сверить итоговые метрики с прогнозами и собрать таблицы RuReviews для отчёта."""

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook

if __package__:
    from .workbook import sheet
else:
    from workbook import sheet

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rureviews_results"
BOOK = ROOT / "docs/RuReviews.xlsx"
LABELS = {"negative": "Отрицательный", "neutral": "Нейтральный", "positive": "Положительный"}
SAMPLES = {"test": "Тест, 200", "holdout": "Доп. тест, 600", "test_noisy": "Опечатки, 200",
           "oof": "Фолды, 800", "oof_noisy": "Фолды с опечатками, 800"}
DEC = "0.0000"
DELTA = "+0.0000;-0.0000;0.0000"
PCT = "0.00%"
NUM = "#,##0"


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def verify(summary, holdout, metrics, classes):
    """Пересчитать F1 и долю верных ответов из матриц ошибок для каждого разбиения."""
    pred = read("predictions")
    extra = read("holdout_predictions")
    assert len(summary) == 6 and summary.index.equals(holdout.index)
    assert len(metrics) == 36 and len(classes) == 90
    assert not classes.duplicated(["sample", "variant", "label"]).any()
    assert not pred.duplicated(["variant", "id"]).any()
    assert not extra.duplicated(["variant", "id"]).any()
    cv = metrics[metrics.split != "test"].groupby("variant").macro_f1
    assert cv.size().eq(5).all()
    np.testing.assert_allclose(cv.mean().loc[summary.index], summary.cv_mean)
    np.testing.assert_allclose(cv.std().loc[summary.index], summary.cv_sd)
    runs = metrics.set_index(["variant", "split"])
    tests = {"test": (pred[pred.split == "test"], 200),
             "holdout": (extra, 600), "oof": (pred[pred.split != "test"], 800)}
    for sample, (table, size) in tests.items():
        truth = table[table.variant == "R"].set_index("id").label
        assert len(truth) == size
        for variant in summary.index:
            rows = table[table.variant == variant].set_index("id")
            assert len(rows) == size and rows.loc[truth.index, "label"].equals(truth)
            groups = rows.groupby("split") if sample == "oof" else [(sample, rows)]
            for split, group in groups:
                expected = holdout.loc[variant] if sample == "holdout" else runs.loc[(variant, split)]
                for col in ["predicted", "noisy_predicted"]:
                    if col not in group:
                        continue
                    cm = pd.crosstab(group.label, group[col]).reindex(
                        index=list(LABELS), columns=list(LABELS), fill_value=0
                    ).to_numpy()
                    assert cm.sum() == len(group)
                    f1 = (2 * cm.diagonal() / (cm.sum(axis=0) + cm.sum(axis=1))).mean()
                    key = "macro_f1" if col == "predicted" else "noisy_macro_f1"
                    np.testing.assert_allclose(f1, expected[key])
                    if col == "predicted":
                        np.testing.assert_allclose(cm.trace() / len(group), expected.accuracy)
                    if sample == "test":
                        np.testing.assert_allclose(expected[key], summary.at[variant, key])
                        np.testing.assert_allclose(expected.accuracy, summary.at[variant, "accuracy"])
    for _, group in classes.groupby("sample"):
        base = group[group.variant == "R"].set_index("label")
        for _, rows in group.groupby("variant"):
            data = rows.set_index("label").loc[list(LABELS)]
            cm = data[[f"pred_{k}" for k in LABELS]].to_numpy()
            np.testing.assert_array_equal(cm.sum(axis=1), data.support)
            np.testing.assert_array_equal(cm.diagonal(), data.correct)
            np.testing.assert_array_equal(base.errors + data.new_vs_R - data.fixed_vs_R, data.errors)
            np.testing.assert_allclose(cm.diagonal() / cm.sum(axis=0), data.precision)
            np.testing.assert_allclose(cm.diagonal() / cm.sum(axis=1), data.recall)
            np.testing.assert_allclose(2 * data.correct / (data.support + cm.sum(axis=0)), data.f1)


def build():
    summary = read("summary").set_index("variant")
    holdout = read("holdout_metrics").set_index("variant")
    metrics = read("metrics")
    classes = read("class_metrics")
    verify(summary, holdout, metrics, classes)
    book = Workbook()
    book.remove(book.active)
    book.properties.title = "RuReviews. Сравнение шести обучающих выборок"
    book.properties.creator = "RuReviews"
    variant = ("variant", "Выборка", 23, None)
    sample = ("sample", "Проверка", 21, None)
    interval = [("delta_ci_low", "Нижняя граница", 16, DELTA),
                ("delta_ci_high", "Верхняя граница", 16, DELTA)]

    main = summary.join(holdout[["macro_f1", "accuracy"]].add_prefix("extra_"))
    main["train_size"] = metrics[metrics.split == "test"].set_index("variant").train_size
    main["correct"] = (600 * main.extra_accuracy).round().astype(int)
    sheet(book, "Сводка", "RuReviews   /   Результаты шести вариантов обучения",
          "R содержит 800 исходных отзывов. H добавляет 112 отзывов WB. S добавляет 1 000 "
          "синтетических текстов, S_control добавляет одни и те же 112 текстов из S.",
          main.reset_index(), [variant, ("train_size", "Обучение, отзывов", 15, NUM),
          ("cv_mean", "Macro-F1 5 фолдов", 16, DEC), ("cv_sd", "Станд. отклонение", 16, DEC),
          ("macro_f1", "Macro-F1 тест 200", 15, DEC), ("accuracy", "Доля верных, 200", 15, PCT),
          ("noisy_macro_f1", "Macro-F1 опечатки", 15, DEC), ("extra_macro_f1", "Macro-F1 тест 600", 15, DEC),
          ("extra_accuracy", "Доля верных, 600", 15, PCT), ("correct", "Верно из 600", 14, NUM)])

    effect = read("synthetic_effect")
    manual = read("manual_effect").rename(columns={"with_H": "variant"})
    for frame in (effect, manual):
        for row in frame.itertuples():
            results = summary if row.sample == "test" else holdout
            diff = results.at[row.variant, "macro_f1"] - results.at[row.base, "macro_f1"]
            np.testing.assert_allclose(row.delta_f1, diff)
        frame["sample"] = frame["sample"].map(SAMPLES)
    pair = [("base", "До", 21, None), ("variant", "После", 21, None),
            ("delta_f1", "Изменение Macro-F1", 16, DELTA), *interval]
    sheet(book, "Синтетика", "Изменение качества при добавлении синтетики",
          "В каждой строке ручная партия фиксирована. Разность рассчитана как результат после "
          "пополнения минус результат до него. Указаны парные 95%-е интервалы для отдельных сравнений.",
          effect, [sample, ("manual", "Отзывов WB", 13, NUM), *pair, ("fixed", "Исправлено", 16, NUM),
          ("new_errors", "Новых ошибок", 14, NUM), ("delta_cv", "Изменение на фолдах", 17, DELTA),
          ("folds_lower", "Снижение на фолдах из 5", 18, NUM)], 2)
    sheet(book, "Ручные отзывы", "Изменение качества после добавления 112 отзывов WB",
          "Состав синтетики внутри пары одинаков. Интервалы получены на 3 000 парных выборках "
          "с возвращением при фиксированных весах моделей.",
          manual, [sample, ("synthetic", "Синтетика, отзывов", 16, NUM), *pair], 2)

    names = [("label", "Класс", 23, None), ("support", "Отзывов", 13, NUM),
             ("precision", "Precision", 14, DEC), ("recall", "Recall", 14, DEC), ("f1", "F1", 13, DEC),
             ("correct", "Верно", 12, NUM), ("errors", "Ошибок", 13, NUM),
             ("fixed_vs_R", "Исправлено к R", 16, NUM), ("new_vs_R", "Новых к R", 15, NUM)]
    classes["label"] = classes.label.map(LABELS)
    for key, name, title in [("holdout", "Классы 600", "Дополнительный тест"),
                              ("test", "Классы 200", "Основной тест"),
                              ("test_noisy", "Опечатки", "Основной тест с опечатками")]:
        sheet(book, name, title + "   /   Ошибки по классам",
              "Число исправленных и новых ошибок определяется по тем же ID относительно R "
              "на этой выборке. Класс соответствует исходной метке RuReviews.",
              classes[classes["sample"] == key], [variant, *names], 2)

    folds = metrics[metrics.split != "test"].pivot(index="variant", columns="split", values="macro_f1")
    sheet(book, "Фолды", "Macro-F1 на пяти валидационных выборках",
          "Каждый фолд содержит 160 исходных отзывов. Из-за пересечения обучающих частей "
          "95%-е интервалы для среднего следует считать ориентировочными.",
          summary.join(folds).reset_index(), [variant, *[(str(i), f"Фолд {i}", 13, DEC) for i in range(1, 6)],
          ("cv_mean", "Среднее", 15, DEC), ("cv_sd", "Станд. отклонение", 16, DEC),
          ("cv_ci_low", "Нижняя граница", 16, DEC), ("cv_ci_high", "Верхняя граница", 16, DEC)])

    lengths = read("accuracy_by_length")
    lengths["length"] = pd.Categorical(lengths.length, categories=["< 45", "45–118", "> 118"], ordered=True)
    sheet(book, "Длина", "Доля верных ответов по длине отзыва на дополнительном тесте",
          "Все синтетические отзывы содержат от 45 до 118 знаков. "
          "Группы построены по этим границам на одних и тех же 600 текстах.",
          lengths.sort_values("length", kind="stable"), [variant, ("length", "Знаков", 24, None),
          ("reviews", "Отзывов в группе", 22, NUM), ("correct", "Верных ответов", 22, NUM),
          ("accuracy", "Доля верных", 21, PCT)])

    words = read("analysis/word_shares_pct")
    words = words[words.word.isin(["деньги", "спасибо", "размер", "доставка", "продавец"])].copy()
    words["label"] = words.label.map(LABELS)
    words[summary.index] = words[summary.index] / 100
    sheet(book, "Словарь", "Доли обучающих отзывов с выбранными словами",
          "Внутри класса слово засчитывается один раз на отзыв. Тестовые тексты и заголовки полей WB исключены.",
          words, [("label", "Класс", 23, None), ("word", "Слово", 19, None),
                  *[(k, k, 21, PCT) for k in summary.index]], 2)
    costs = read("exposure").set_index("variant").join(summary[["seconds", "rss_mib"]])
    costs["total"] = metrics.groupby("variant").seconds.sum()
    sheet(book, "Обучение", "Показы исходных отзывов и затраты на обучение",
          "Показы подсчитаны в 200 пакетах по 64 примера в итоговом запуске. "
          "Время приведено для последнего прогона без векторизации. RSS измерялась выборочно.",
          costs.reset_index(), [variant, ("train_size", "Обучение, отзывов", 17, NUM),
          ("draws", "Всего показов", 17, NUM), ("draws_R", "Показов R", 17, NUM),
          ("mean_views_R", "На один отзыв R", 18, "0.00"), ("seconds", "Итоговый запуск, с", 17, "0.00"),
          ("total", "Все 6 запусков, с", 18, "0.00"), ("rss_mib", "RSS, МиБ", 16, "0.00")])
    BOOK.parent.mkdir(exist_ok=True)
    book.save(BOOK)
    saved = load_workbook(BOOK)
    assert all(len(ws.tables) == 1 and ws.max_row > 4 for ws in saved)
    print(f"{BOOK.name} содержит {len(saved.worksheets)} листов, 36 запусков, 6 итоговых моделей")


if __name__ == "__main__":
    build()
