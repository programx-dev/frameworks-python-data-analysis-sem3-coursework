"""Подготовка исходных фотографий и разметки COCO для ноутбуков AOD-4."""

import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile


SPLITS = ("train", "valid", "test")
COCO = Path("Annotations/COCO Annotation format")
SOURCE = "https://data.mendeley.com/datasets/cd5z895tr2/1"


def _complete(dataset: Path) -> bool:
    for split in SPLITS:
        folder = dataset / "Images" / split
        metadata = dataset / COCO / split / "_annotations.coco.json"
        if not folder.is_dir() or not metadata.is_file():
            return False
        try:
            images = json.loads(metadata.read_text(encoding="utf-8"))["images"]
            names = {p.name for p in folder.iterdir() if p.is_file() and p.stat().st_size}
            if not images or any(image["file_name"] not in names for image in images):
                return False
        except (ValueError, KeyError, TypeError):
            return False
    return True


def _extract(archive: Path, dataset: Path) -> None:
    dataset.mkdir(parents=True, exist_ok=True)
    base = dataset.resolve()
    with ZipFile(archive) as source, TemporaryDirectory(dir=base) as tmp:
        partial = Path(tmp) / "current"
        for member in source.infolist():
            path = Path(member.filename.replace("\\", "/"))
            parts = path.parts
            if member.is_dir() or path.anchor or ":" in member.filename:
                continue
            if ".." in parts or "__MACOSX" in parts or len(parts) < 3:
                continue
            if parts[-2] not in SPLITS:
                continue
            if parts[-3] == "Images" and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                target = base.joinpath(*parts[-3:])
            elif parts[-4:-2] == COCO.parts and path.name == "_annotations.coco.json":
                target = base.joinpath(*parts[-4:])
            else:
                continue
            if not target.resolve().is_relative_to(base):
                raise ValueError(f"Недопустимый путь в архиве: {member.filename}")
            if target.is_file() and target.stat().st_size == member.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as src, partial.open("wb") as dst:
                copyfileobj(src, dst)
            partial.replace(target)


def ensure_aod4(root: Path) -> Path:
    """Вернуть папку AOD 4, при необходимости распаковав недостающие файлы."""
    raw = root / "data/raw"
    dataset = raw / "aod4/AOD 4"
    if _complete(dataset):
        return dataset
    for archive in (raw / "AOD 4.zip", root / "AOD 4.zip"):
        if archive.is_file():
            _extract(archive, dataset)
            if _complete(dataset):
                return dataset
    raise FileNotFoundError(
        f"В {dataset} не хватает фотографий или разметки COCO. "
        f"Скачайте AOD 4.zip с {SOURCE} и положите архив в {raw}."
    )
