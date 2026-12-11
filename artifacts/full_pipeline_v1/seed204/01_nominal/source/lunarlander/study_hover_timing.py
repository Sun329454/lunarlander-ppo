"""Fixed four-action, ten-step short hover with three paired attitude treatments."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
import pandas as pd
from .study_hover_factorial import TIMING_ARMS,SEEDS,STEPS,SCENES,ROOT,train,evaluate,source,sha
from .provenance import record_provenance

OUT=ROOT/'artifacts/hover_timing_v1'
def main():
    OUT.mkdir(exist_ok=False)
    protocol=dict(arms=TIMING_ARMS,seeds=SEEDS,steps=STEPS,validation=[258000,258024],
                  test=[260000,260099],scenes=SCENES,init={s:sha(source(s)) for s in SEEDS},
                  primary='combined_20_2 physical_pad_success; conditional vs uniform for timing; each vs short for adoption',
                  acceptance='gain >=5 pp, >=2 seeds improved, nominal loss <=3 pp, strong timeout increase <=3 pp',
                  shared_cost='pre-contact descending; clip((.15-y)/.15) times [0.30 capped squared theta/.35 + 0.15 capped squared omega/.30]; conditional additionally applies position and outward-speed weights')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    record_provenance(OUT)
    with ProcessPoolExecutor(3) as pool:
        frozen=list(pool.map(partial(train,out=OUT,validation_start=258000), product(TIMING_ARMS,SEEDS)))
        (OUT/'frozen.json').write_text(json.dumps(frozen,indent=2))
        records=[row for batch in pool.map(partial(evaluate,out=OUT,test_start=260000),frozen) for row in batch]
    data=pd.DataFrame(records)
    assert len(data)==3600 and not data.duplicated(['arm','training_seed','scenario','seed']).any()
    data.to_csv(OUT/'episodes.csv',index=False)

if __name__=='__main__':
    main()
