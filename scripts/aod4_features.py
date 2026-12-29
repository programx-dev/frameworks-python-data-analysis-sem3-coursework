"""Признаки готовых изображений AOD-4 для FID и t-SNE. Веса Inception фиксированы."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate
from pytorch_fid.inception import FID_WEIGHTS_URL, InceptionV3


ROOT = Path(__file__).resolve().parents[1]
READY = ROOT / "aod_ready"
OUTPUT = ROOT / "aod_runs/analysis"
WEIGHTS_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def read_ids(tag, role):
    path = READY / "lists" / f"{tag}_{role}.txt"
    ids = path.read_text(encoding="utf-8").splitlines()
    if not ids or len(ids) != len(set(ids)) or any(not k.replace("_", "").isalnum() for k in ids):
        raise ValueError(f"Проверьте список {path}")
    return ids


def inception():
    hub = ROOT / "data/raw/torch/hub"
    weights = hub / "checkpoints" / FID_WEIGHTS_URL.rsplit("/", 1)[-1]
    if not weights.is_file():
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(FID_WEIGHTS_URL, str(weights), hash_prefix=WEIGHTS_SHA256)
    with weights.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"Не совпала контрольная сумма {weights}")

    previous = torch.hub.get_dir()
    try:
        torch.hub.set_dir(str(hub))
        # Приводим файлы разного размера к 299 × 299 перед объединением в батч.
        model = InceptionV3([3], resize_input=False, requires_grad=False)
        return model.eval().to(memory_format=torch.channels_last)
    finally:
        torch.hub.set_dir(previous)


def read_rgb(path):
    with Image.open(path) as image:
        # Большие JPEG декодируем в уменьшенном виде до перевода в float32.
        if max(image.size) > 1600:
            image.draft("RGB", (400, 400))
            image.thumbnail((1024, 1024))
        return np.array(image.convert("RGB"))


def resize(rgb):
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
    return interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)


def cache_key(paths):
    digest = hashlib.sha256(WEIGHTS_SHA256.encode())
    for path in paths:
        if path.name.startswith("H_"):
            digest.update(b"draft-1024")
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def extract(ids, batch_size=12):
    """По одному вектору из 2048 признаков на изображение, в порядке входных ID."""
    paths = [READY / "images" / f"{key}.jpg" for key in ids]
    return extract_paths(paths, batch_size)


@torch.inference_mode()
def extract_paths(paths, batch_size=12, device="cpu"):
    """Извлекает признаки для произвольных путей, сохраняя порядок кадров."""
    device = torch.device(device)
    cache = OUTPUT / "features"
    cache.mkdir(parents=True, exist_ok=True)
    model = None
    batches = []
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(previous_threads, 6))
        with ThreadPoolExecutor(max_workers=1) as pool:
            for start in range(0, len(paths), 240):
                block = paths[start:start + 240]
                suffix = "" if device.type == "cpu" else f"-{device.type}"
                target = cache / f"{cache_key(block)}{suffix}.npy"
                if target.is_file():
                    features = np.load(target, allow_pickle=False)
                else:
                    if model is None:
                        model = inception().to(device)
                    parts = []
                    for i in range(0, len(block), batch_size):
                        decoded = pool.map(read_rgb, block[i:i + batch_size])
                        batch = torch.cat([resize(rgb) for rgb in decoded])
                        parts.append(model(batch.to(device))[0].flatten(1).cpu().numpy())
                    features = np.concatenate(parts)
                    temp = target.with_suffix(".tmp.npy")
                    np.save(temp, features)
                    temp.replace(target)
                    print(f"Inception: {start + len(block)} / {len(paths)}", flush=True)
                if features.shape != (len(block), 2048) or not np.isfinite(features).all():
                    raise ValueError(f"Повреждён файл признаков {target}")
                batches.append(features)
    finally:
        torch.set_num_threads(previous_threads)
    return np.concatenate(batches)


if __name__ == "__main__":
    keys = [key for role in ("R", "H", "S") for key in read_ids("final", role)]
    print(extract(keys).shape)
