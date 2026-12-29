"""Run selected AOD-4 scenarios with one common configuration."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("cv", "final", "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scenario", type=int, choices=range(1, 7), nargs="+", default=range(1, 7))
    parser.add_argument("--phase", choices=(*PHASES, "all"), required=True)
    args = parser.parse_args()
    phases = PHASES if args.phase == "all" else (args.phase,)
    for phase in phases:
        for scenario in args.scenario:
            splits = [f"fold{i}" for i in range(1, 6)] if phase == "cv" else ["final"]
            for split in splits:
                print(f"{phase} | scenario {scenario} | {split}", flush=True)
                cmd = [sys.executable, "-u", str(ROOT / "scripts/run_aod4_training.py"),
                       "--run-id", args.run_id, "--config", str(args.config.resolve()),
                       "--scenario", str(scenario), "--split", split]
                if phase == "test":
                    cmd.append("--test-only")
                subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
