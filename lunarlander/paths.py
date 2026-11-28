"""Shared repository paths, independent of the current working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / 'artifacts'
RUNS_DIR = ARTIFACTS_DIR / 'runs'
RESULTS_DIR = ARTIFACTS_DIR / 'results'
FIGURES_DIR = ARTIFACTS_DIR / 'figures'
DEMOS_DIR = ARTIFACTS_DIR / 'demos'
DOCS_DIR = ROOT / 'docs'
CHECKS_DIR = ARTIFACTS_DIR / 'checks'
