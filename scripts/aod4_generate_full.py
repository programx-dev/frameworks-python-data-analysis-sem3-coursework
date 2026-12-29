"""Generate the 750 augmentations and 2250 procedural AOD-4 scenes."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from aod4_pilot import ROOT, RAW, SEED, SIZE, augment, compose, cv, gray, load_boxes, np, pd, save

OUT = ROOT / 'data/synthetic/aod4/full'
QUOTAS = {'augmented': {'bird': 225, 'drone': 525},
          'generated': {'bird': 675, 'drone': 1575}}


def generate(target):
    split = pd.read_csv(ROOT / 'aod_ready/real_split.csv')
    assert split.groupby('group').fold.nunique().max() == 1
    train = split[split.fold > 0]
    annotations = load_boxes()
    seen = set(split.sha)
    metadata = []
    cv.setNumThreads(1)
    for folder, quota in QUOTAS.items():
        labels = target / folder / 'labels'
        labels.mkdir(parents=True)
        counts = Counter()
        for attempt in range(30):
            # Prefer diversity in each pass before reusing a source.
            shuffled = train.sample(frac=1, random_state=SEED + attempt)
            priority = shuffled.groupby(['kind', 'group']).cumcount()
            for row in shuffled.loc[priority.sort_values(kind='stable').index].itertuples():
                if counts[row.kind] >= quota[row.kind]:
                    continue
                image = cv.imread(str(RAW / 'Images' / row.split / row.file_name))
                assert image.shape == (SIZE, SIZE, 3)
                boxes = np.array(annotations[row.split, row.file_name], dtype=float)
                index = sum(counts.values())
                seed = SEED + int(row.id[1:]) + attempt * 3000
                rng = np.random.default_rng(seed)
                if folder == 'generated':
                    cloudy = index % 2 == 1
                    result = compose(image, boxes, rng, cloudy)
                    if result is None:
                        continue
                    image = result[0]
                    method = 'light_clouds' if cloudy else 'clear_sky'
                    prefix = 'gen'
                else:
                    image, method = augment(image, boxes, index, rng)
                    prefix = 'aug'
                key = f'{prefix}_{index+1:04}'
                path = target / folder / 'images' / f'{key}.jpg'
                save(path, image)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in seen:
                    path.unlink()
                    continue
                assert (boxes[:, 1:3] >= 0).all() and (boxes[:, 3:5] > 0).all()
                assert (boxes[:, 1:3] + boxes[:, 3:5] <= SIZE + 1e-8).all()
                boxes_yolo = boxes.copy()
                boxes_yolo[:, 1:3] += boxes[:, 3:5] / 2
                boxes_yolo[:, 1:] /= SIZE
                np.savetxt(labels / f'{key}.txt', boxes_yolo, fmt='%d %.9f %.9f %.9f %.9f')
                light = gray(image)
                metadata.append(dict(
                    image_id=key, folder=folder, source_id=row.id, filename=row.file_name,
                    source_group=row.group, fold=row.fold, method=method, seed=seed, sha256=digest,
                    bird_count=sum(boxes[:,0]==0), drone_count=sum(boxes[:,0]==1),
                    brightness=round(light.mean(),2), contrast=round(light.std(),2),
                ))
                counts[row.kind] += 1
                seen.add(digest)
                if sum(counts.values()) % 250 == 0:
                    print(folder, sum(counts.values()), flush=True)
                if counts == quota:
                    break
            if counts == quota:
                break
        if counts != quota:
            raise RuntimeError(f'{folder}: {counts} / {quota}')
    with (target / 'metadata.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=metadata[0])
        writer.writeheader()
        writer.writerows(metadata)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.full-', dir=OUT.parent) as temp:
        target = Path(temp) / 'complete'
        generate(target)
        target.rename(OUT)


if __name__ == '__main__':
    main()
