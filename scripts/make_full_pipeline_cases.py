"""Outcome-selected explanations of a recovered timeout and a new failure.

These are explanatory cases, not representative videos or adoption evidence.
The separate main demo script retains the cases fixed before training.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from lunarlander.compare import compose
from lunarlander.study_full_pipeline import read, write, sha
from lunarlander.study_full_recheck import verify
from scripts.make_full_pipeline_demos import record, check_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recheck', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol, study = verify(args.recheck)
    source = args.recheck / 'test.csv'
    if sha(source) != read(args.recheck / 'test_completed.json')['sha256']:
        raise ValueError('Changed locked test data')
    data = pd.read_csv(source)
    keys = ['model', 'wind', 'turb', 'seed']
    baseline = data[data.arm == 'baseline'].set_index(keys).sort_index()
    candidate = data[data.arm == 'settle'].set_index(keys).sort_index()
    if not baseline.index.equals(candidate.index):
        raise ValueError('Unpaired case data')
    groups = [
        ('recovered_timeout', '超时救回案例',
         (baseline.timeout == 1) & (candidate.success == 1)),
        ('regressed', '新增失败案例',
         (baseline.success == 1) & (candidate.success == 0)),
    ]
    out = args.recheck / 'cases'
    out.mkdir(exist_ok=False)
    entries, cards = [], []
    for name, title, mask in groups:
        matches = baseline.index[mask]
        if len(matches) == 0:
            raise ValueError(f'No case for {name}')
        model, wind, turb, seed = map(int, matches[0])
        folder = out / name
        folder.mkdir()
        results = {}
        for arm in ('baseline', 'settle'):
            result = record(folder, study, model, seed, [wind, turb], arm,
                            protocol['compensation'], finish=protocol['candidates'][arm])
            check_test(result, data, model, arm, seed, [wind, turb])
            results[arm] = result
        compose(folder / 'baseline.mp4', folder / 'settle.mp4', folder / 'comparison.mp4',
                f'{title}：按测试结果选取，不代表平均效果')
        entries.append(dict(category=name, eligible_cases=len(matches), model=model,
                            wind=wind, turb=turb, seed=seed, results=results))
        cards.append(f'<h2>{title}</h2><p>模型 {model}，W={wind}，T={turb}，环境种子 {seed}</p>'
                     f'<video controls preload="metadata" style="width:100%" src="{name}/comparison.mp4"></video>')
    write(out / 'selection.json', dict(
        posthoc=True,
        selection='First by model, wind, turb, seed within each declared outcome category; both gain and regression shown.',
        purpose='Mechanism illustration only; does not change the preregistered decision or fixed-seed demos.',
        data_sha256=sha(source), source_sha256=sha(Path(__file__)), cases=entries,
        all_match_locked_test_and_headless=True))
    (out / 'index.html').write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>收尾规则解释案例</title>'
        '<body style="font-family:Arial,SimHei,sans-serif;color:black;max-width:1200px;margin:24px auto">'
        '<h1>收尾规则解释案例</h1><p>两段均按测试结果事后选取：一段原超时被救回，一段原成功变失败。'
        '各类别按模型、风况、环境种子排序取第一例。这些视频用于解释行为，不代表平均收益或已通过采用门槛。</p>'
        + ''.join(cards) + '<p><a href="../report.md">完整样本及门槛判定</a></p></body></html>',
        encoding='utf-8')
    print('Two outcome-selected paired cases verified against headless and locked test records.')


if __name__ == '__main__':
    main()
