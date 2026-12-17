"""Event-based train/val/test splits for CrisisMMD v2.0.

Owner: <data-split owner>

TODO (data-split owner) - put your split code here:
- Split by event (evaluation on unseen disasters), not by random tweet.
- Keep all images of one tweet (same tweet_id) in the same split.
- Use cfg["seed"] so everyone gets identical splits.
- Write {train,val,test}.parquet to cfg["splits_dir"] (Google Drive), never to git.
"""


def make_splits(df, cfg):
    """Return {"train": df_train, "val": df_val, "test": df_test}."""
    raise NotImplementedError


def save_splits(splits, out_dir):
    """Write each split to <out_dir>/<name>.parquet."""
    raise NotImplementedError