"""Build the fixed manual AOD-4 set from both Label Studio exports."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from prepare_annotation_tasks import ROOT, indexed

CLASSES = ["bird", "drone"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_boxes(item):
    active = [a for a in item['annotations'] if not a.get('was_cancelled')]
    if len(active) != 1:
        raise ValueError(f"Проверьте число ответов для {item['data']['file_name']}")
    boxes = []
    for mark in active[0]['result']:
        if mark['type'] != 'rectanglelabels':
            continue
        v = mark['value']
        if v.get('rotation', 0) or mark.get('image_rotation', 0):
            raise ValueError(f"Рамка с поворотом для {item['data']['file_name']}")
        label, = v['rectanglelabels']
        x, y = v['x'] / 100, v['y'] / 100
        boxes.append([CLASSES.index(label), x, y, x + v['width'] / 100, y + v['height'] / 100])
    return np.array(boxes, dtype=float).reshape(-1, 5)


def match(a, b):
    lo = np.maximum(a[:, None, 1:3], b[None, :, 1:3])
    hi = np.minimum(a[:, None, 3:], b[None, :, 3:])
    intersection = np.prod(np.maximum(hi - lo, 0), axis=2)
    area_a = np.prod(a[:, 3:] - a[:, 1:3], axis=1)
    area_b = np.prod(b[:, 3:] - b[:, 1:3], axis=1)
    iou = intersection / np.maximum(area_a[:, None] + area_b - intersection, 1e-12)

    score = (iou >= 0.5) * (len(a) + 1) + iou
    i, j = linear_sum_assignment(score, maximize=True)
    if len(a) != len(b):
        reason = 'разное число рамок'
    elif not len(a):
        reason = 'нет рамок'
    elif not np.array_equal(a[i, 0], b[j, 0]):
        reason = 'разные классы'
    elif (iou[i, j] < 0.5).any():
        reason = 'IoU ниже 0,5'
    else:
        reason = ''
    return (a[i] + b[j]) / 2, iou[i, j], reason


def signature(boxes):
    return '+'.join(sorted({CLASSES[int(b[0])] for b in boxes})) or 'empty'


def load_image(path):
    with Image.open(path) as source:
        return source.convert('RGB')


def write_pair(target, key, image, boxes):
    coords = boxes[:, 1:]
    assert len(boxes) and np.isfinite(boxes).all(), key
    assert np.isin(boxes[:, 0], [0, 1]).all(), key
    assert coords.min() >= -1e-6 and coords.max() <= 1 + 1e-6, key
    coords = np.clip(coords, 0, 1)
    size = coords[:, 2:] - coords[:, :2]
    assert (size > 0).all(), key

    # YOLO хранит класс, координаты центра, ширину и высоту рамки.
    data = np.column_stack([boxes[:, 0], coords[:, :2] + size / 2, size])
    image.save(target / 'images' / f'{key}.jpg', quality=95)
    np.savetxt(target / 'labels' / f'{key}.txt', data, fmt=['%d'] + ['%.9f'] * 4)




def rebuild(target):
    egor, nikita = [indexed('image', person) for person in ('egor', 'nikita')]
    if egor.keys() != nikita.keys():
        raise ValueError(f'Нет пары для sample_id {egor.keys() ^ nikita.keys()}')

    photo_paths = list((ROOT / "data/images").rglob("*.jpg"))
    photos = {path.name: path for path in photo_paths}
    if len(photos) != len(photo_paths):
        raise ValueError("Duplicate manual image names")
    # Эти решения относятся только к проверенным расхождениям.
    reviewed = {27, 35, 68, 69, 73, 80}
    manual, rows = [], []
    for sid in sorted(egor):
        left, right = egor[sid]['data'], nikita[sid]['data']
        path = photos[left['file_name']]
        if path.name != right['file_name'] or not (left['image_sha256'] == right['image_sha256'] == digest(path)):
            raise ValueError(f'Фотографии не совпадают для sample_id {sid}')

        a, b = read_boxes(egor[sid]), read_boxes(nikita[sid])
        boxes, overlaps, reason = match(a, b)
        if reason:
            if sid not in reviewed or not len(b):
                raise ValueError(f'Требуется проверка фото {sid}: {reason}')
            boxes = b
        rows.append({
            'sample_id': sid, 'file': path.name, 'egor': signature(a), 'nikita': signature(b),
            'n_egor': len(a), 'n_nikita': len(b), 'min_iou': overlaps.min() if overlaps.size else '',
            'auto_agreed': not reason, 'accepted': True, 'box_source': 'nikita' if reason else 'mean', 'reason': reason,
        })
        manual.append((path, boxes))

    if len(manual) != 103:
        raise ValueError(f"Expected 103 manual photos, got {len(manual)}")
    for folder in ("images", "labels", "lists"):
        (target / folder).mkdir(parents=True, exist_ok=True)
    ids = []
    for path, boxes in manual:
        key = "H_" + path.stem
        write_pair(target, key, load_image(path), boxes)
        ids.append(key)
    with (target / "manual_audit.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for split in ("final", *(f"fold{i}" for i in range(1, 6))):
        (target / "lists" / f"{split}_H.txt").write_text(
            "\n".join(ids) + "\n", encoding="utf-8"
        )
    for cache in ("labels.cache", "images.cache"):
        (target / cache).unlink(missing_ok=True)
    print(f"Manual AOD-4: {len(ids)} photos, audit and YOLO labels exported")


if __name__ == "__main__":
    rebuild(ROOT / "aod_ready")
