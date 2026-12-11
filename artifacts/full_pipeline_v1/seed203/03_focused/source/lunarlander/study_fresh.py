"""Independent from-scratch PPO cohort; no inherited weights or optimizer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from .paths import ROOT
from .provenance import record_provenance

SEEDS = (101, 102, 103, 104, 105)
STEPS = 2097152


def train_one(job):
    out, seed = job
    folder = out / f"seed{seed}"
    folder.mkdir()
    command = [sys.executable, "-m", "lunarlander.train", "--seed", str(seed),
               "--steps", str(STEPS), "--run-dir", str(folder),
               "--domain", "randomized", "--wind-distribution", "focused-v1",
               "--environment-version", "friction-v1", "--reward-version", "goal-v1",
               "--validation-every", "262144", "--validation-seed-start", "580000",
               "--validation-episodes", "25", "--validation-scenarios",
               "nominal", "wind", "combined_20_2"]
    with (folder / "stdout.log").open("w") as stdout, (folder / "stderr.log").open("w") as stderr:
        subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, check=True)
    result = json.loads((folder / "completed.json").read_text())
    assert result["actual_steps"] == STEPS
    return seed, result["best_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("workers must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(training_seeds=SEEDS, steps_per_model=STEPS,
                    initialization="PPO constructor: random network, empty optimizer; no init-model",
                    environment="friction-v1", reward="goal-v1", distribution="focused-v1",
                    observation=8, actions=4, validation=[580000, 580024],
                    test=[600000, 600099],
                    comparison="same frozen checkpoint with/without compensation; no extra PPO steps",
                    purpose="independent replication, separate from historical 15-input D0 cohort",
                    adoption="at least +3pp equal-grid success, 3/5 seeds improve; nominal and 20/2 loss <=3pp; timeout rise <=3pp")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    record_provenance(args.output)
    with ThreadPoolExecutor(args.workers) as pool:
        frozen = list(pool.map(train_one, [(args.output, s) for s in SEEDS]))
    (args.output / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(json.dumps(dict(completed=len(frozen), steps=STEPS*len(frozen))), flush=True)


if __name__ == "__main__":
    main()
