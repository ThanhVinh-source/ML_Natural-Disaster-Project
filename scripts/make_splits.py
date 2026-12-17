"""Regenerate the split files.

Colab:  !cd /content/ML_Natural-Disaster-Project && PYTHONPATH=src python scripts/make_splits.py
Local:  python scripts/make_splits.py --data-dir <path/to/CrisisMMD_v2> --out-dir data/splits
        (after `pip install -e .`; data/ is git-ignored)
"""
import argparse

import yaml

from crisis.data.dataset import add_labels, load_raw
from crisis.data.splits import make_splits, save_splits

cfg = yaml.safe_load(open("configs/default.yaml"))

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default=cfg["data_dir"])
parser.add_argument("--out-dir", default=cfg["splits_dir"])
args = parser.parse_args()

df = add_labels(load_raw(args.data_dir))
save_splits(make_splits(df, cfg), args.out_dir)