"""Read CrisisMMD v2.0 and build the label columns used by the models.

The raw files contain one row per tweet-image pair. ``load_raw`` adds the
event name; ``add_labels`` creates the model targets and analysis columns.
"""
import glob
import os

import pandas as pd

INFO_MAP = {"informative": 1, "not_informative": 0}
SEVERITY_MAP = {"little_or_no_damage": 0, "mild_damage": 1, "severe_damage": 2}

_KEEP_RAW = [
    "tweet_id", "image_id", "event", "tweet_text", "image_path",
    "text_info", "image_info", "image_damage",
    "text_info_conf", "image_info_conf",
]


def load_raw(root):
    """Read event TSVs under ``root`` into a single DataFrame."""
    files = sorted(
        glob.glob(os.path.join(root, "files_individual_events", "*_final_data.tsv"))
    )
    if not files:
        raise FileNotFoundError(
            f"No *_final_data.tsv files in {root}/files_individual_events"
        )

    frames = []
    for path in files:
        frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        frame["event"] = os.path.basename(path).replace("_final_data.tsv", "")
        missing = set(_KEEP_RAW) - set(frame.columns)
        if missing:
            raise ValueError(
                f"Missing columns {sorted(missing)} in {path}. "
                f"Found: {list(frame.columns)}"
            )
        frames.append(frame[_KEEP_RAW])

    df = pd.concat(frames, ignore_index=True)
    n_before = len(df)
    df = df.drop_duplicates(subset=["tweet_id", "image_id"]).reset_index(drop=True)
    if len(df) != n_before:
        print(f"load_raw: dropped {n_before - len(df)} duplicate (tweet_id, image_id) rows")
    return df


def add_labels(df):
    """Add informativeness targets, disagreement, severity and confidence fields.

    ``y_info`` is the OR of text and image informativeness. Unrecognized
    informativeness labels are excluded; missing severity labels remain NA.
    """
    out = df.copy()
    out["y_text"] = out["text_info"].str.strip().str.lower().map(INFO_MAP)
    out["y_image"] = out["image_info"].str.strip().str.lower().map(INFO_MAP)

    invalid = out[["y_text", "y_image"]].isna().any(axis=1)
    if invalid.any():
        print(f"add_labels: dropping {int(invalid.sum())} rows without a valid informativeness label")
        out = out.loc[~invalid].copy()

    out["y_text"] = out["y_text"].astype(int)
    out["y_image"] = out["y_image"].astype(int)
    out["y_info"] = (out["y_text"] | out["y_image"]).astype(int)
    out["disagree"] = (out["y_text"] != out["y_image"]).astype(int)
    out["severity"] = (
        out["image_damage"].str.strip().str.lower().map(SEVERITY_MAP).astype("Int64")
    )
    for column in ("text_info_conf", "image_info_conf"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out["tweet_id"] = out["tweet_id"].astype("int64")

    columns = [
        "tweet_id", "image_id", "event", "tweet_text", "image_path",
        "y_text", "y_image", "y_info", "disagree", "severity",
        "text_info_conf", "image_info_conf",
    ]
    return out[columns].reset_index(drop=True)


def load_split(name, cfg):
    """Read ``train``, ``val`` or ``test`` from ``cfg["splits_dir"]``."""
    if name not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split {name!r}; expected 'train', 'val' or 'test'.")
    return pd.read_parquet(os.path.join(cfg["splits_dir"], f"{name}.parquet"))