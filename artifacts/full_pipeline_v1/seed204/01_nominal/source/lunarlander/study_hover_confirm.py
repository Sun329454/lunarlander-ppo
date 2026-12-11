"""One matched confirmation of duration, attitude and combined-action proposals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from functools import partial
from itertools import product
import json
from pathlib import Path
import pandas as pd

from .provenance import record_provenance
from .study_hover_factorial import ARMS, SEEDS, STEPS, SCENES, source, sha, train, evaluate


def train_logged(task, out):
    arm, seed = task
    with (out/f'{arm}_{seed}.log').open('w') as log:
        with redirect_stdout(log), redirect_stderr(log):
            return train(task, out=out, validation_start=528000)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()
    if a.workers < 1:
        p.error('workers must be positive')
    a.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(arms=ARMS, seeds=SEEDS, steps_per_model=STEPS, scenes=SCENES,
                    initial={str(s): sha(source(s)) for s in SEEDS},
                    validation=[528000,528024], test=[530000,530099],
                    comparisons='long-short isolates 0.2 to 0.4 s; angle-long, six-long, both-long and factorial interaction',
                    acceptance='vs short: strong success >=5pp, >=2/3 seeds improve; nominal loss <=3pp; strong timeout rise <=3pp',
                    note='continuation experiment; independent from fresh random-initialized PPO cohort; no source model or reward change beyond listed factors')
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    record_provenance(a.output)
    with ProcessPoolExecutor(a.workers) as pool:
        frozen = list(pool.map(partial(train_logged, out=a.output), product(ARMS,SEEDS)))
        (a.output/'frozen.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
        rows = [r for batch in pool.map(partial(evaluate,out=a.output,test_start=530000), frozen) for r in batch]
    df = pd.DataFrame(rows)
    assert len(df)==6000 and not df.duplicated(['arm','training_seed','scenario','seed']).any()
    df.to_csv(a.output/'episodes.csv',index=False)
    print(df.groupby(['arm','scenario']).physical_pad_success.mean().to_string(),flush=True)


if __name__=='__main__':
    main()
