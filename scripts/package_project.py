"""Validate and package course deliverables, preserving raw experiment evidence."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import pandas as pd
from reportlab.pdfgen import canvas
from pypdf import PdfReader
from lunarlander.paths import ROOT, DOCS_DIR, RESULTS_DIR, CHECKS_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--slide-images', type=Path, help='Optional folder of 15 rendered slide PNGs.')
    p.add_argument('--output', type=Path, default=ROOT.parent/'项目7_LunarLander_孙家桢_金珂琪.zip')
    a = p.parse_args()
    target = a.output.resolve()
    if target.is_relative_to(ROOT):
        p.error('--output must be outside the repository to avoid including an archive in itself.')
    if a.slide_images is not None:
        images = sorted(a.slide_images.glob('slide-*.png'), key=lambda x: int(x.stem.split('-')[-1]))
        assert len(images) == 15, f'Expected 15 final slides, found {len(images)}'
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        c = canvas.Canvas(str(DOCS_DIR/'课堂展示.pdf'), pagesize=(960, 540))
        c.setTitle('LunarLander 自动着陆系统：课堂展示')
        c.setAuthor('孙家桢、金珂琪')
        for i, path in enumerate(images):
            c.drawImage(str(path), 0, 0, width=960, height=540)
            c.bookmarkPage(str(i))
            c.addOutlineEntry(f'Slide {i+1}', str(i))
            c.showPage()
        c.save()
    for required in ['docs/项目报告.pdf', 'docs/课堂展示.pdf', 'README.md',
                     'requirements.txt', 'artifacts/results/episodes.csv']:
        assert (ROOT/required).is_file(), required
    episodes = pd.read_csv(RESULTS_DIR/'episodes.csv')
    groups = episodes.groupby(['policy', 'scenario'])
    assert len(episodes) == 1800 and len(groups) == 18
    assert groups.size().eq(100).all() and groups.seed.nunique().eq(100).all()
    assert not ((episodes.success == 1) & ((episodes.crashed == 1) | (episodes.out_of_bounds == 1))).any()
    assert (episodes.pad_success <= episodes.success).all()
    assert len(PdfReader(DOCS_DIR/'课堂展示.pdf').pages) == 15
    report = PdfReader(DOCS_DIR/'项目报告.pdf')
    assert '孙家桢' in report.pages[0].extract_text()

    # Include project folders and root documentation, never local environments or Git internals.
    excluded_dirs = {'.git', '.venv', 'venv', '__pycache__', '.pytest_cache', '.mypy_cache'}
    manifest = CHECKS_DIR / 'SHA256SUMS.txt'
    files = [ROOT/name for name in ['README.md', 'requirements.txt', '.gitignore', '.gitattributes']]
    for folder in ['lunarlander', 'scripts', 'tests', 'docs', 'artifacts']:
        files.extend(path for path in (ROOT/folder).rglob('*') if path.is_file()
                     and not (excluded_dirs & set(path.relative_to(ROOT).parts))
                     and path != manifest
                     and path != RESULTS_DIR/'slides_data.json'
                     and path.suffix not in {'.pyc', '.pyo'}
                     and not (path.suffix == '.log' and path.stat().st_size == 0))
    files.sort()
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest.write_text(''.join(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' +
                               path.relative_to(ROOT).as_posix() + '\n' for path in files), encoding='utf-8', newline='\n')
    files.append(manifest)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, ROOT.name + '/' + path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
    print(json.dumps({'archive': str(target), 'bytes': target.stat().st_size, 'files': len(files),
                      'report_pages': len(report.pages), 'slides': 15, 'test_episodes': len(episodes)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
