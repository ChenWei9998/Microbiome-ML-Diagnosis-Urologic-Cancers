"""Entry-point runner for the leakage-free urologic cancer microbiome evaluation pipeline."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
IN_DIR = ROOT / 'inputs'
SPLITS_DIR = ROOT / 'splits'
CODE_DIR = ROOT / 'code'

REQUIRED_INPUTS = ['sample_manifest.csv', 'genus.csv', 'alpha.tsv', 'split.csv']


def main() -> None:
    IN_DIR.mkdir(exist_ok=True)
    split_dst = IN_DIR / 'split.csv'
    split_src = SPLITS_DIR / 'split.csv'
    if not split_dst.exists() and split_src.exists():
        shutil.copy2(split_src, split_dst)

    missing = [name for name in REQUIRED_INPUTS if not (IN_DIR / name).exists()]
    if missing:
        print(
            'Missing abundance/metadata files in inputs/: '
            + ', '.join(missing)
            + '\nRaw sequencing reads are archived at NCBI (PRJNA842560, PRJEB22327) and NGDC (CRA003441).\n'
            + 'To reproduce all tables and figures locally, place the compiled genus/alpha/manifest files '
            + 'from Supplementary Data 1 into inputs/ and re-run `python main.py`.'
        )
        sys.exit(1)

    env = os.environ.copy()
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('OMP_NUM_THREADS', '1')

    for script, args in [
        ('diversity_and_differential.py', []),
        ('model_evaluation.py', []),
        ('plot_figures.py', [str(ROOT / 'figures')]),
    ]:
        cmd = [sys.executable, str(CODE_DIR / script), *args]
        print('Running:', ' '.join(cmd))
        subprocess.run(cmd, env=env, check=True)

    print('Pipeline finished. Outputs written to results/ and figures/.')


if __name__ == '__main__':
    main()
