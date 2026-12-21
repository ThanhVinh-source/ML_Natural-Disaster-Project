"""Create deterministic, event-based train / validation / test splits."""
import os

from crisis.data.preprocess import add_clean_text, drop_cross_event_duplicates

DEFAULT_SPLIT = {
    "train_events": [
        "hurricane_harvey", "hurricane_irma", "california_wildfires",
        "mexico_earthquake",
    ],
    "val_events": ["srilanka_floods", "iraq_iran_earthquake"],
    "test_events": ["hurricane_maria"],
}


def make_splits(df, cfg):
    """Return train, val and test DataFrames, each containing whole events.

    Cleaned text shared across different events is removed before splitting
    to prevent leakage. Fixed event assignments make the result deterministic.
    """
    split_cfg = {**DEFAULT_SPLIT, **(cfg.get("split") or {})}
    groups = {
        "train": split_cfg["train_events"],
        "val": split_cfg["val_events"],
        "test": split_cfg["test_events"],
    }

    events = set(df["event"].unique())
    chosen = [event for group in groups.values() for event in group]
    unknown = set(chosen) - events
    if unknown:
        raise ValueError(f"Unknown events {sorted(unknown)}. Available: {sorted(events)}")
    if len(chosen) != len(set(chosen)):
        raise ValueError("An event appears in more than one split.")
    unused = events - set(chosen)
    if unused:
        print(f"make_splits: events not used in any split: {sorted(unused)}")

    df = add_clean_text(df)
    df, n_dropped = drop_cross_event_duplicates(df)
    print(f"make_splits: dropped {n_dropped} rows whose text also appears in another event")

    splits = {
        name: df[df["event"].isin(event_names)].reset_index(drop=True)
        for name, event_names in groups.items()
    }

    tweet_splits = {}
    for name, split_df in splits.items():
        for tweet_id in split_df["tweet_id"].unique():
            previous = tweet_splits.get(tweet_id)
            if previous is not None and previous != name:
                raise ValueError(f"tweet_id {tweet_id} is in both {previous} and {name}")
            tweet_splits[tweet_id] = name

        severity_counts = split_df["severity"].value_counts().reindex(
            [0, 1, 2], fill_value=0
        )
        print(
            f"make_splits: {name:5s} rows={len(split_df):6d} "
            f"tweets={split_df.tweet_id.nunique():6d} "
            f"y_info={split_df.y_info.mean():.2f} "
            f"disagree={split_df.disagree.mean():.2f} "
            f"severity(0/1/2)={severity_counts.tolist()}"
        )
        if (severity_counts == 0).any():
            print(f"  WARNING: split '{name}' has no examples of at least one severity class")
    return splits


def save_splits(splits, out_dir):
    """Create ``out_dir`` and save each split as a Parquet file."""
    os.makedirs(out_dir, exist_ok=True)
    for name, split_df in splits.items():
        path = os.path.join(out_dir, f"{name}.parquet")
        split_df.to_parquet(path, index=False)
        print(f"saved {name}: {split_df.shape} -> {path}")