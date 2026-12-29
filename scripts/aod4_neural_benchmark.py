"""Benchmark three local FP16 inpainting configurations on AOD-4."""
import argparse
import csv
import gc
import json
from html import escape
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from diffusers import LCMScheduler, StableDiffusionInpaintPipeline
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / 'data/synthetic/aod4/pilot_v2'
OUT = PILOT.parent / 'neural_benchmark'
SIZE = 512
LCM_CONFIGS = [('inpaint_4', 4), ('inpaint_6', 6), ('background_4', 4)]
STANDARD_CONFIGS = [('inpaint_10', 10), ('inpaint_20', 20), ('background_10', 10)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--standard', action='store_true', help='Run without LCM')
    args = parser.parse_args()
    configs = STANDARD_CONFIGS if args.standard else LCM_CONFIGS
    output = OUT.with_name('neural_benchmark_standard') if args.standard else OUT
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    print(torch.cuda.get_device_name(0), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    split = {r['id']: r for r in csv.DictReader((ROOT / 'aod_ready/real_split.csv').open())}
    pilot = list(csv.DictReader((PILOT / 'metadata.csv').open()))
    examples = []
    for r in [r for r in pilot if r['method'] in ('clear_sky', 'light_clouds')][:10]:
        source = split[r['source_id']]
        assert int(source['fold']) > 0
        path = ROOT / 'data/raw/aod4/AOD 4/Images' / source['split'] / source['file_name']
        image = Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        boxes = [list(map(float, line.split())) for line in
                 (PILOT / 'generated/labels' / (r['image_id'] + '.txt')).read_text().splitlines()]
        examples.append((r, image, boxes))
    if len(examples) != 10:
        raise ValueError("Expected 10 eligible pilot sources")
    started = perf_counter()
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        ROOT / 'data/raw/sd15-inpainting', dtype=torch.float16, variant='fp16',
        safety_checker=None, requires_safety_checker=False, local_files_only=True,
    )
    if not args.standard:
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        pipe.load_lora_weights(ROOT / 'data/raw/sd15-inpainting-lcm', local_files_only=True)
        pipe.fuse_lora()
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_model_cpu_offload()
    setup_seconds = perf_counter() - started
    print(f'Pipeline setup: {setup_seconds:.1f} s', flush=True)
    (output / 'environment.json').write_text(json.dumps({
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'lcm': not args.standard, 'setup_seconds': round(setup_seconds, 2),
        'model_revision': (ROOT / 'data/raw/sd15-inpainting/revision.txt').read_text().strip(),
    }, indent=2))
    rows, html = [], []
    offload = 'model'
    for config, steps in configs:
        html.append(f'<h2 id="{config}">{config}</h2><section>')
        for i, (record, source, boxes) in enumerate(examples):
            ident = record['image_id']
            input_image = source
            mask = Image.new('L', source.size, 255)
            if config.startswith('inpaint'):
                # Use original COCO-derived coordinates from source for protected objects.
                # Recover the unshifted positions from COCO below.
                labels = split[record['source_id']]
                boxes = original_boxes(labels)
                draw = ImageDraw.Draw(mask)
                for _, x, y, w, h in boxes:
                    draw.rectangle(((x-w/2)*SIZE-3,(y-h/2)*SIZE-3,
                                    (x+w/2)*SIZE+3,(y+h/2)*SIZE+3), fill=0)
            else:
                input_image = Image.open(PILOT/'assets/backgrounds'/f'{ident}.png').convert('RGB').resize(source.size)
            prompt = ('uniform dark night sky, realistic low light' if float(record['brightness']) < 60
                      else 'photograph of open sky, blue or grey, subtle soft clouds, realistic daylight')
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = perf_counter()
            def infer():
                return pipe(prompt, negative_prompt='birds, drone, aircraft, text, buildings, smoke',
                            image=input_image, mask_image=mask, height=SIZE, width=SIZE,
                            num_inference_steps=steps, guidance_scale=5 if args.standard else 1.0,
                            generator=torch.Generator('cpu').manual_seed(4200+i)).images[0]

            result = None
            try:
                result = infer()
            except torch.cuda.OutOfMemoryError:
                if rows or offload == 'sequential':
                    raise
            if result is None:
                pipe.remove_all_hooks()
                pipe.to('cpu')
                gc.collect()
                torch.cuda.empty_cache()
                pipe.unet.set_attention_slice('auto')
                pipe.enable_sequential_cpu_offload()
                offload = 'sequential'
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                result = infer()
            if config.startswith('inpaint'):
                result = Image.composite(result, source, mask)
            else:
                for j, (_, x, y, w, h) in enumerate(boxes):
                    cutout = Image.open(PILOT/'assets/objects'/f'{ident}_{j}.png').convert('RGBA')
                    cutout = cutout.resize(tuple(max(1, round(d/2)) for d in cutout.size),Image.Resampling.LANCZOS)
                    result.paste(cutout, (round((x-w/2)*SIZE)-3, round((y-h/2)*SIZE)-3), cutout)
            torch.cuda.synchronize()
            seconds = perf_counter() - started
            name = f'{config}_{i+1:02}'
            result.save(output/f'{name}.jpg', quality=95)
            preview = Image.new('RGB',(2*SIZE,SIZE))
            preview.paste(source); preview.paste(result,(SIZE,0))
            preview.save(output/f'{name}_review.jpg', quality=88)
            (output/f'{name}.txt').write_text(''.join(' '.join(map(str,b))+'\n' for b in boxes))
            row = dict(config=config, steps=steps, size=SIZE, source=record['source_id'], offload=offload, seconds=round(seconds,2),
                       peak_alloc_mib=round(torch.cuda.max_memory_allocated()/2**20),
                       peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
            rows.append(row)
            with (output/'timings.csv').open('w',newline='') as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                writer.writerows(rows)
            print(name, row, flush=True)
            html.append(f'<figure><figcaption>{escape(name)} · {seconds:.1f} с</figcaption><img loading="lazy" src="{name}_review.jpg"></figure>')
            (output/'index.html').write_text(
                '<!doctype html><meta charset="utf-8"><title>AOD-4 GPU</title>'
                '<style>body{background:#16191d;color:white;font:16px system-ui;max-width:1280px;margin:auto}img{width:100%}section{display:grid;grid-template-columns:repeat(2,1fr)}figure{margin:8px}</style>'
                '<h1>Пилот Stable Diffusion · 512 × 512</h1><p>Слева исходник, справа результат.</p>'
                '<a href="timings.csv">Замеры</a>' + ''.join(html) + '</section>',encoding='utf-8')
        html.append('</section>')
        print(config,'median',median(r['seconds'] for r in rows if r['config']==config),flush=True)


def original_boxes(source):
    split = source['split']
    path = ROOT / 'data/raw/aod4/AOD 4/Annotations/COCO Annotation format' / split / '_annotations.coco.json'
    coco = json.loads(path.read_text())
    image = next(im for im in coco['images'] if Path(im['file_name']).name == source['file_name'])
    classes = {c['id']: c['name'].lower() for c in coco['categories']}
    boxes = []
    for ann in coco['annotations']:
        if ann['image_id'] == image['id']:
            x,y,w,h = ann['bbox']
            boxes.append([int(classes[ann['category_id']]=='drone'),(x+w/2)/image['width'],
                          (y+h/2)/image['height'],w/image['width'],h/image['height']])
    return boxes


if __name__ == '__main__':
    main()
