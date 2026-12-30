"""This file saves the predictions of all models in the same format, which helps to:
- Calibrate and train the routing later without running the models again (save_preds);
- Compare how expensive each model is, in ms per row (measure_cost_ms).
"""
import os
import sys
import time

import numpy as np
import pandas as pd


def save_preds(name, parts, cost_ms, cfg):
    """Write <drive_dir>/preds/<name>.parquet.

    parts: {"train": (df, p), "val": (df, p), "test": (df, p)}.
    "train" must hold cross-validated predictions (cv_predict), never predictions of a model on its own training rows
    p is the model's prediction for each row of df:
      - informative: one probability per row, saved in column p
      - severity: three probabilities per row, saved in columns p0 (little/none), p1 (mild) and p2 (severe)
    """
    frames = []
    for split, (df, p) in parts.items():
        p = np.asarray(p, dtype=float)
        if len(p) != len(df) or not np.isfinite(p).all():
            raise ValueError(f"{name}/{split}: {len(p)} predictions for {len(df)} rows, or NaN values")
        out = df[["tweet_id", "image_id"]].reset_index(drop=True)
        out["split"] = split
        if p.ndim == 1:
            out["p"] = p.clip(1e-6, 1 - 1e-6) # avoid exactly 0 or 1: calibration takes log(p / (1 - p))
        else:
            for k in range(p.shape[1]):
                out[f"p{k}"] = p[:, k]
        out["cost_ms"] = cost_ms
        frames.append(out)
    table = pd.concat(frames, ignore_index=True)
    if table["image_id"].duplicated().any():
        raise ValueError(f"{name}: duplicated image_id")
    path = os.path.join(cfg["drive_dir"], "preds", f"{name}.parquet")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.to_parquet(path, index=False)
    print("saved", table.shape, "->", path)


def measure_cost_ms(predict, df, batch_size=32, warmup=3, batches=20):
    """Median time per row (ms) of predict(batch_df), from raw text/image file to probability."""
    torch = sys.modules.get("torch")
    sync = torch.cuda.synchronize if torch and torch.cuda.is_available() else (lambda: None)
    rows = df.sample(batch_size * (warmup + batches), random_state=0)
    times = []
    for i in range(warmup + batches):
        batch = rows.iloc[i * batch_size:(i + 1) * batch_size]
        sync()
        start = time.perf_counter()
        predict(batch)
        sync()
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times[warmup:])) / batch_size