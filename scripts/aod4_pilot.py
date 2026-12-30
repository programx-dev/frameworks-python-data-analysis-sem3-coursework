"""CPU pilot. Run from repository root after preparing the fixed AOD-4 baseline."""
from pathlib import Path
import hashlib
import json

import cv2 as cv
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/aod4/AOD 4'
OUT = ROOT / 'data/synthetic/aod4/pilot_v2'
SIZE = 1024
SEED = 42


def save(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), image, [cv.IMWRITE_JPEG_QUALITY, 96] if path.suffix == ".jpg" else []):
        raise IOError(path)


def load_boxes():
    result = {}
    for split in ['train', 'valid', 'test']:
        data = json.loads((RAW / 'Annotations/COCO Annotation format' / split /
                           '_annotations.coco.json').read_text())
        names = {im['id']: Path(im['file_name']).name for im in data['images']}
        labels = {c['id']: c['name'].lower() for c in data['categories']}
        for a in data['annotations']:
            name = labels[a['category_id']]
            if name in ('bird', 'drone'):
                key = (split, names[a['image_id']])
                result.setdefault(key, []).append([int(name == 'drone'), *a['bbox']])
    return result


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def augment(image, boxes, index, rng):
    if index % 3 == 0:
        boxes[:, 1] = SIZE - boxes[:, 1] - boxes[:, 3]
        return cv.flip(image, 1), 'horizontal_flip'
    level = gray(image).mean()
    target = level + (rng.uniform(24, 36) if level < 135 else -rng.uniform(24, 36))
    gamma = np.log(target / 255) / np.log(level / 255)
    lut = np.rint(255 * (np.arange(256) / 255) ** gamma).astype('uint8')
    result = cv.LUT(image, lut)
    if index % 3 == 1:
        return result, f'gamma_{gamma:.4f}'
    noise = rng.normal(0, rng.uniform(7, 10), (SIZE, SIZE, 1))
    return np.clip(result + noise, 0, 255).astype('uint8'), f'gamma_{gamma:.4f}_noise'


def compose(image, boxes, rng, cloudy):
    # Estimate the local sky from a ring outside each object.
    patches = []
    for _, x, y, w, h in boxes:
        x0, y0 = int(x) - 6, int(y) - 6
        x1, y1 = int(np.ceil(x + w)) + 6, int(np.ceil(y + h)) + 6
        if min(x0, y0, SIZE-x1, SIZE-y1) < 0 or min(w, h) < 14:
            return
        patch = image[y0:y1, x0:x1].astype('float32')
        ring = np.concatenate([patch[:4].reshape(-1, 3), patch[-4:].reshape(-1, 3),
                               patch[:, :4].reshape(-1, 3), patch[:, -4:].reshape(-1, 3)])
        sky = np.median(ring, axis=0)
        if np.percentile(abs(ring - sky), 95) > 10:
            return
        diff = np.max(abs(patch - sky), axis=2)
        mask = np.clip((diff - 6) / 16, 0, 1)
        if (mask > .5).mean() < .045 or (mask > .5).mean() > .78:
            return
        _, components, stats, _ = cv.connectedComponentsWithStats((mask > 0).astype('uint8'))
        mask[stats[components, cv.CC_STAT_AREA] < 6] = 0
        mask = cv.GaussianBlur(mask, (3, 3), .6)
        mask[:2] = mask[-2:] = 0
        mask[:, :2] = mask[:, -2:] = 0
        patches.append((x0, y0, patch, mask, sky))
    color = np.mean([p[-1] for p in patches], axis=0)
    if np.max(abs(color - [p[-1] for p in patches])) > 18:
        return
    # Match the local sky and keep texture faint, especially at night.
    level = float(color.mean())
    strength = min(1., (level + 5) / 65, (260 - level) / 55)
    exposure = rng.uniform(5, 11) if level < 70 else rng.choice([-1, 1]) * rng.uniform(5, 11)
    gradient = rng.uniform(14, 23) if not cloudy else rng.uniform(7, 13)
    field = np.broadcast_to(np.linspace(-gradient, gradient, SIZE)[:, None],
                            (SIZE, SIZE)).copy()
    if cloudy:
        clouds = rng.normal(size=(4, 7)).astype('float32')
        field += 6 * np.maximum(cv.resize(clouds, (SIZE, SIZE), interpolation=cv.INTER_CUBIC), 0)
    field += rng.normal(0, .6, field.shape)
    background = np.clip(color + strength * field[..., None] + exposure, 0, 255).astype('uint8')
    scene = background.copy()
    objects = []
    # Translate the whole group while preserving object sizes, orientation and spacing.
    angle = rng.uniform(0, 2 * np.pi)
    distance = rng.uniform(28, 68)
    dx, dy = np.rint(distance * np.array([np.cos(angle), np.sin(angle)])).astype(int)
    for x, y, patch, mask, sky in patches:
        x, y = x + dx, y + dy
        h, w = mask.shape
        if min(x, y, SIZE-x-w, SIZE-y-h) < 0:
            return
        dest = scene[y:y+h, x:x+w]
        if abs(gray(dest).mean() - sky.mean()) > 22:
            return
        alpha = mask[..., None]
        # Adjust the crop to the exposure of its new surroundings.
        adjustment = np.clip(np.median(dest, axis=(0, 1)) - sky, -14, 14)
        adjusted = np.clip(patch + adjustment, 0, 255)
        dest[:] = np.rint(alpha * adjusted + (1-alpha) * dest)
        objects.append(np.dstack((patch, mask * 255)).astype('uint8'))
    boxes[:, 1:3] += [dx, dy]
    return scene, background, objects


def preview(image, boxes):
    tile = cv.resize(image, (320, 320), interpolation=cv.INTER_AREA)
    for cls, x, y, w, h in boxes:
        a, b, c, d = np.rint(np.array([x,y,x+w,y+h])*320/SIZE).astype(int)
        cv.rectangle(tile, (a,b), (c,d), (0,210,255) if cls else (80,255,60), 1)
    return tile

def main():
    split = pd.read_csv(ROOT / 'aod_ready/real_split.csv')
    assert split.groupby('group').fold.nunique().max() == 1
    train = split[split.fold > 0].sample(frac=1, random_state=SEED)
    annotations = load_boxes()
    records = []
    used = set()
    for folder, prefix in [('generated', 'gen'), ('augmented', 'aug')]:
        tiles = []
        counts = {'bird': 0, 'drone': 0}
        for row in train.itertuples():
            if counts[row.kind] >= {'bird': 15, 'drone': 35}[row.kind] or row.sha in used:
                continue
            if sum(r['source_group'] == row.group for r in records) >= 2:
                continue
            image = cv.imread(str(RAW / 'Images' / row.split / row.file_name))
            assert image.shape == (SIZE, SIZE, 3)
            boxes = np.array(annotations[row.split, row.file_name], dtype=float)
            original = boxes.copy()
            index = len(tiles)
            key = f'{prefix}_{index+1:04}'
            seed = SEED + int(row.id[1:])
            rng = np.random.default_rng(seed)
            if folder == 'generated':
                cloudy = index % 2 == 1
                result = compose(image, boxes, rng, cloudy)
                if result is None:
                    continue
                output, background, objects = result
                method = 'light_clouds' if cloudy else 'clear_sky'
                save(OUT / 'assets/backgrounds' / (key+'.png'), background)
                for j, obj in enumerate(objects):
                    save(OUT / 'assets/objects' / f'{key}_{j}.png', obj)
            else:
                output, method = augment(image, boxes, index, rng)
            base = OUT / folder
            save(base / 'images' / (key+'.jpg'), output)
            labels = base / 'labels'
            labels.mkdir(exist_ok=True)
            boxes_yolo = boxes.copy()
            boxes_yolo[:, 1:3] += boxes[:, 3:5] / 2
            boxes_yolo[:, 1:] /= SIZE
            assert (boxes[:, 1:3] >= 0).all() and (boxes[:, 1:3]+boxes[:, 3:] <= SIZE).all()
            np.savetxt(labels / (key+'.txt'), boxes_yolo, fmt='%d %.9f %.9f %.9f %.9f')
            tile = np.hstack([preview(image, original), preview(output, boxes)])
            cv.putText(tile, key, (5,20), cv.FONT_HERSHEY_SIMPLEX, .55, (0,0,255), 2)
            tiles.append(tile)
            counts[row.kind] += 1
            used.add(row.sha)
            light = gray(output)
            records.append(dict(image_id=key, source_id=row.id, filename=row.file_name,
                                source_group=row.group, fold=row.fold, method=method, seed=seed,
                                bird_count=sum(boxes[:,0]==0), drone_count=sum(boxes[:,0]==1),
                                brightness=round(light.mean(),2), contrast=round(light.std(),2)))
            if len(tiles) == 50:
                break
        if len(tiles) != 50:
            raise RuntimeError(f'Insufficient eligible sources: {counts}')
        for i in range(0, 50, 10):
            grid = np.vstack([np.hstack(tiles[j:j+2]) for j in range(i,i+10,2)])
            save(OUT / 'review' / f'{prefix}_{i+1:02}-{i+10:02}.jpg', grid)
    files = list(OUT.glob('*/images/*.jpg'))
    assert len({hashlib.sha256(p.read_bytes()).digest() for p in files}) == 100
    pd.DataFrame(records).to_csv(OUT / 'metadata.csv', index=False)
    write_gallery()


def write_gallery():
    metadata = pd.read_csv(OUT / 'metadata.csv').set_index('image_id')
    methods = metadata['method']
    categories = [
        ('aug', 'Аугментации', [
            ('flip', 'Горизонтальное отражение', methods.eq('horizontal_flip')),
            ('brightness', 'Коррекция яркости',
             methods.str.startswith('gamma_') & ~methods.str.endswith('_noise')),
            ('noise', 'Коррекция яркости и шум', methods.str.endswith('_noise')),
        ]),
        ('gen', 'Генерация новых сцен', [
            ('clear', 'Чистое небо с градиентом яркости', methods.eq('clear_sky')),
            ('clouds', 'Небо с лёгкой облачностью', methods.eq('light_clouds')),
        ]),
    ]
    sections = []
    for prefix, section, variants in categories:
        links = ' · '.join(
            f'<a href="#{anchor}">{title} ({mask.sum()})</a>'
            for anchor, title, mask in variants
        )
        count = sum(mask.sum() for _, _, mask in variants)
        sections.append(f'<section id="{prefix}"><h2>{section} ({count})</h2><nav>{links}</nav>')
        for anchor, title, mask in variants:
            sections.append(
                f'<section id="{anchor}"><h3>{title} ({mask.sum()})</h3><div class="grid">'
            )
            for key in metadata.index[mask]:
                index = int(key.split('_')[1]) - 1
                start = index // 10 * 10
                sheet = f'review/{prefix}_{start+1:02}-{start+10:02}.jpg'
                column, row = index % 2, index % 10 // 2
                sections.append(f'<article><h4>{key}</h4><div class="pair">')
                for offset, caption in enumerate(['Исходный кадр AOD-4', 'Результат']):
                    x = (2 * column + offset) * 100 / 3
                    y = row * 25
                    sections.append(
                        f'<figure><figcaption>{caption}</figcaption>'
                        f'<div class="frame" role="img" aria-label="{key} · {caption}" '
                        f'style="background-image:url({sheet});background-position:{x:.5f}% {y}%">'
                        f'</div></figure>'
                    )
                sections.append('</div></article>')
            sections.append('</div></section>')
        sections.append('</section>')

    gallery = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AOD-4 · Проверка пилота</title>
<style>
body{background:#16191d;color:white;font:16px system-ui;margin:auto;max-width:1280px;padding:0 12px}
header{background:#16191d;padding:12px 0}
a{color:#8ed8ff}
.grid,.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
article{background:#22262b;padding:12px;border-radius:8px}
h4{margin:0 0 8px}figure{margin:0;display:grid;grid-template-rows:1fr auto}
figcaption{padding:0 0 6px;font-size:14px}
.frame{aspect-ratio:1;background-size:400% 500%;background-repeat:no-repeat}
@media(max-width:850px){.grid{grid-template-columns:1fr}}
</style>
<header><h1>Проверка синтетики AOD-4</h1>
<p>100 пар. В каждой паре показаны исходник и результат со своими рамками.</p>
<nav><a href="#aug">50 аугментаций</a> · <a href="#gen">50 сгенерированных сцен</a> ·
<a href="metadata.csv">Данные о кадрах</a></nav>
<p><span style="color:#50ff3c">Зелёная рамка — птица</span> ·
<span style="color:#ffd200">Жёлтая рамка — дрон</span></p></header>"""
    (OUT / 'index.html').write_text(gallery + ''.join(sections) + '</html>', encoding='utf-8')


if __name__ == '__main__':
    main()
