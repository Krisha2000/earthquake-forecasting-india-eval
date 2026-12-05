#!/usr/bin/env python3
"""Render 12 manuscript figures from archived inputs without touching the evidence."""
import argparse, os, subprocess, sys
from pathlib import Path

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=base.parent / 'figures_unified_release')
parser.add_argument('--overwrite-figures', action='store_true', help='Allow replacing figures in the output directory.')
args = parser.parse_args()
output = args.output.resolve()
allowed = (base.parent / 'figures_unified_release').resolve()
if output != allowed and not output.is_relative_to(Path('/tmp')):
    parser.error('Output must be figures_unified_release or a directory under /tmp.')
output.mkdir(parents=True, exist_ok=True)
existing = list(output.glob('*.png')) + list(output.glob('*.pdf'))
if existing and not args.overwrite_figures:
    parser.error('Output already contains figures. Use --overwrite-figures to replace them, or choose a fresh directory under /tmp.')
env = os.environ.copy()
env['UNIFIED_FIGURE_OUTPUT'] = str(output)
env.setdefault('MPLCONFIGDIR', '/tmp/mpl-unified')
for name in ('main_figures.py', 'supplement_figures.py', 'array_figures.py'):
    subprocess.run([sys.executable, str(base / name)], env=env, check=True)
print('Generated 10 summary-backed PDF/PNG figure pairs in', output)
print('SKIPPED 10 (cell support map) and 16 (ROC/PR): required labels, geographic boundary, and forecast arrays are not included.')
