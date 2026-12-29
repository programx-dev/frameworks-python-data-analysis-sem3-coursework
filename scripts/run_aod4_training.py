"""Run, resume and evaluate one AOD-4 scenario using its prepared YOLO lists."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from PIL import Image, ImageEnhance, ImageFilter
from time import perf_counter

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import psutil
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "aod_ready/scenarios"
RUNS = ROOT / "aod_runs"
NVIDIA = Path("/usr/lib/wsl/lib/nvidia-smi")


class PilotPause(Exception):
    """Stop a pilot after a fully saved epoch."""


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def resources(path, stop, start):
    process = psutil.Process()
    psutil.cpu_percent()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(("seconds", "gpu_percent", "gpu_used_mib", "cpu_percent",
                             "wsl_ram_used_mib", "wsl_ram_available_mib", "train_tree_rss_mib"))
        while not stop.is_set():
            gpu = ["", ""]
            if NVIDIA.is_file():
                try:
                    output = subprocess.run(
                        [str(NVIDIA), "--query-gpu=utilization.gpu,memory.used",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=3, check=True,
                    ).stdout.splitlines()[0]
                    gpu = [value.strip() for value in output.split(",")]
                except (subprocess.SubprocessError, IndexError):
                    pass
            memory = psutil.virtual_memory()
            rss = 0
            for child in [process, *process.children(recursive=True)]:
                try:
                    rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            writer.writerow((round(perf_counter() - start, 2), *gpu, psutil.cpu_percent(),
                             round((memory.total - memory.available) / 2**20),
                             round(memory.available / 2**20), round(rss / 2**20)))
            file.flush()
            stop.wait(2)


def options(a):
    config = dict(epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                  workers=a.workers, amp=False, cache=False, optimizer="AdamW",
                  lr0=0.002, nbs=16, seed=42, deterministic=True, patience=0,
                  fraction=a.fraction, pretrained=False, plots=False, save=True,
                  mosaic=0, mixup=0, copy_paste=0, degrees=0, translate=0, scale=0,
                  fliplr=0, hsv_h=0, hsv_s=0, hsv_v=0)
    if a.config:
        config.update(json.loads(a.config.read_text()))
    return config


def train(a, dataset, folder):
    config = options(a)
    yaml = dataset / "data.yaml"
    experiment = dict(data=str(yaml), config=config, validate_each_epoch=a.split != "final")
    request_path = folder / "experiment.json"
    if request_path.exists() and json.loads(request_path.read_text()) != experiment:
        raise ValueError(f"Different settings already saved in {folder}. Use a new run ID.")
    save_json(request_path, experiment)

    completed = folder / "train_done.json"
    weights = folder / "weights" / "last.pt"
    backup = folder / "resume.pt"
    if completed.is_file():
        if not weights.is_file():
            raise FileNotFoundError(weights)
        print(f"Already trained: {folder}", flush=True)
        return
    timing = folder / "epoch_times.csv"
    completed_rows = list(csv.DictReader(timing.open())) if timing.is_file() else []
    n_epochs = int(config["epochs"])
    if completed_rows and int(completed_rows[-1]["epoch"]) >= n_epochs and weights.is_file():
        save_json(completed, {"weights": str(weights), "recovered": True})
        return
    resuming = backup.is_file() or weights.is_file()
    model = YOLO(str(backup if backup.is_file() else weights) if resuming else "yolo26n.yaml")
    elapsed = {}
    seen = set()

    def mark_start(trainer):
        if trainer.device.type == "cuda":
            torch.cuda.synchronize(trainer.device)
        elapsed["start"] = perf_counter()

    def mark_train_end(trainer):
        if trainer.device.type == "cuda":
            torch.cuda.synchronize(trainer.device)
        elapsed["train"] = perf_counter() - elapsed["start"]

    def save_backup(trainer):
        candidate = folder / "resume.tmp"
        shutil.copyfile(trainer.last, candidate)
        candidate.replace(backup)

    def mark_fit_end(trainer):
        epoch = trainer.epoch + 1
        if epoch > trainer.epochs or epoch in seen or "train" not in elapsed:
            return
        seen.add(epoch)
        if trainer.device.type == "cuda":
            torch.cuda.synchronize(trainer.device)
        row = dict(epoch=epoch, train_frames=len(trainer.train_loader.dataset),
                   train_seconds=round(elapsed["train"], 3),
                   total_seconds=round(perf_counter()-elapsed["start"], 3),
                   peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20)
                   if trainer.device.type == "cuda" else 0)
        with timing.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row)
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print("EPOCH_TIMING", row, flush=True)
        if a.pause_after == epoch and epoch < n_epochs:
            if not backup.is_file():
                raise FileNotFoundError(backup)
            raise PilotPause

    model.add_callback("on_train_epoch_start", mark_start)
    model.add_callback("on_train_epoch_end", mark_train_end)
    model.add_callback("on_model_save", save_backup)
    model.add_callback("on_fit_epoch_end", mark_fit_end)
    if str(config["device"]) != "cpu":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    if resuming:
        model.train(resume=True, data=str(yaml), save_dir=str(folder))
    else:
        model.train(data=str(yaml), val=a.split != "final", save_dir=str(folder), **config)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    save_json(completed, {"weights": str(weights), "wall_seconds": round(perf_counter()-start, 3)})
    backup.unlink(missing_ok=True)


def distorted_dataset(dataset, mode):
    """Build paired test copies without changing geometry or training inputs."""
    test_list = dataset / "test.txt"
    fingerprint = hashlib.sha256(test_list.read_bytes()).hexdigest()[:16]
    root = RUNS / "test_inputs" / fingerprint / mode
    images, labels = root / "images", root / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    paths = []
    for line in test_list.read_text().splitlines():
        original = Path(line)
        target = images / original.name
        label = labels / f"{original.stem}.txt"
        if not target.is_file():
            with Image.open(original) as image:
                result = (ImageEnhance.Brightness(image).enhance(0.65) if mode == "dark"
                          else image.filter(ImageFilter.GaussianBlur(radius=1.5)))
                temporary = target.with_suffix(".tmp")
                result.save(temporary, format="JPEG", quality=96)
                temporary.replace(target)
        if not label.is_file():
            shutil.copyfile(original.parent.parent / "labels" / label.name, label)
        paths.append(str(target))
    (root / "test.txt").write_text("\n".join(paths) + "\n")
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {json.dumps(str(root))}\n"
                    "train: test.txt\nval: test.txt\ntest: test.txt\nnames:\n  0: bird\n  1: drone\n")
    return yaml


def evaluate(dataset, folder):
    if not (folder / "train_done.json").is_file():
        raise ValueError(f"Training has not finished: {folder}")
    experiment = json.loads((folder / "experiment.json").read_text())
    config = experiment["config"]
    for mode in ("original", "dark", "blur"):
        result_path = folder / ("test_metrics.json" if mode == "original" else f"test_{mode}_metrics.json")
        if result_path.exists():
            print(f"Already evaluated {mode}: {folder}", flush=True)
            continue
        model = YOLO(str(folder / "weights" / "last.pt"))
        yaml = dataset / "data.yaml" if mode == "original" else distorted_dataset(dataset, mode)
        start = perf_counter()
        result = model.val(data=str(yaml), split="test", imgsz=config["imgsz"], batch=config["batch"],
                           device=config["device"], workers=config["workers"], half=False,
                           plots=True, save_json=True, save_dir=str(folder / f"test_{mode}"))
        save_json(result_path, dict(
            map50=float(result.box.map50), map50_95=float(result.box.map),
            precision=float(result.box.mp), recall=float(result.box.mr),
            ap_by_class={label: float(result.box.maps[i]) for i, label in enumerate(["bird", "drone"])},
            seconds=round(perf_counter()-start, 3),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--split", choices=[*(f"fold{i}" for i in range(1, 6)), "final"], default="fold1")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=1)
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--pause-after", type=int, help="Pause pilot after saving this epoch")
    args = parser.parse_args()
    if args.test_only and args.split != "final":
        parser.error("--test-only requires --split final")
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("Use a single folder name for --run-id")
    torch.set_num_threads(args.threads)
    scenario, = SCENARIOS.glob(f"{args.scenario:02}_*")
    dataset = scenario / args.split
    folder = RUNS / args.run_id / scenario.name / args.split
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(f"Another process is using {folder}") from None
    stop = threading.Event()
    sampler = threading.Thread(target=resources, args=(folder / "resources.csv", stop, perf_counter()))
    sampler.start()
    try:
        if args.test_only:
            evaluate(dataset, folder)
        else:
            train(args, dataset, folder)
    except PilotPause:
        print(f"Paused after epoch {args.pause_after}: {folder / 'resume.pt'}", flush=True)
    finally:
        stop.set()
        sampler.join()
        lock.close()


if __name__ == "__main__":
    main()
