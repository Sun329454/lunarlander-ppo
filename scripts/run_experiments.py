"""Run the four original experiments without overwriting existing runs."""
import subprocess
import sys
from contextlib import ExitStack
from lunarlander.paths import ROOT, RUNS_DIR

EXPERIMENTS = [
    (42, .01, 'ppo_seed42'),
    (43, .01, 'ppo_seed43'),
    (44, .01, 'ppo_seed44'),
    (42, 0., 'ppo_noentropy_seed42'),
]


def main():
    existing = [name for _, _, name in EXPERIMENTS if (RUNS_DIR/name/'config.json').exists()]
    if existing:
        raise SystemExit('Runs already exist: ' + ', '.join(existing) +
                         '. Run this command in a fresh code copy without artifacts/runs/.')
    jobs = []
    with ExitStack() as files:
        for seed, entropy, name in EXPERIMENTS:
            folder = RUNS_DIR / name
            folder.mkdir(parents=True, exist_ok=True)
            out = files.enter_context((folder/'stdout.log').open('w', encoding='utf-8'))
            err = files.enter_context((folder/'stderr.log').open('w', encoding='utf-8'))
            proc = subprocess.Popen([
                sys.executable, '-u', '-m', 'lunarlander.train', '--seed', str(seed),
                '--entropy', str(entropy), '--name', name,
                '--environment-version','legacy-v3',
                '--reward-version','original','--selection','return','--validation-scenarios','nominal',
            ], stdout=out, stderr=err, cwd=ROOT)
            jobs.append((name, proc))
            print(f'Started {name}, PID {proc.pid}', flush=True)
        codes = []
        for name, proc in jobs:
            code = proc.wait()
            codes.append(code)
            print(f'Finished {name}: exit {code}', flush=True)
    # Retain actual error output, but remove empty stderr files.
    for name, _ in jobs:
        error_log = RUNS_DIR / name / 'stderr.log'
        if error_log.stat().st_size == 0:
            error_log.unlink()
    return int(any(codes))


if __name__ == '__main__':
    raise SystemExit(main())
