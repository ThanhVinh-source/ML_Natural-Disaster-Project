"""Text cleaning and cross-event duplicate handling for CrisisMMD."""
import html
import os
import re

import pandas as pd

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_RT_RE = re.compile(r"^\s*RT\s+@\w+:?\s*", flags=re.I)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def clean_text(text):
    """Normalize URLs, mentions, retweet prefixes and hashtag words."""
    text = html.unescape(text)
    text = _RT_RE.sub("", text)
    text = _URL_RE.sub(" <url> ", text)
    text = _MENTION_RE.sub(" <user> ", text)
    text = _HASHTAG_RE.sub(
        lambda match: " " + _CAMEL_RE.sub(
            " ", match.group(1).replace("_", " ")
        ) + " ",
        text,
    )
    return re.sub(r"\s+", " ", text).strip()


def add_clean_text(df):
    """Return a copy of ``df`` with a ``text_clean`` column."""
    out = df.copy()
    out["text_clean"] = out["tweet_text"].map(clean_text)
    return out


def drop_cross_event_duplicates(df):
    """Remove non-empty cleaned text that occurs in multiple events."""
    keys = df["text_clean"].str.lower()
    shared = keys.ne("") & df.groupby(keys)["event"].transform("nunique").gt(1)
    return df.loc[~shared].copy(), int(shared.sum())


def find_missing_images(df, root):
    """Return a boolean Series indicating missing image files under ``root``."""
    return ~df["image_path"].map(lambda path: os.path.exists(os.path.join(root, path)))
