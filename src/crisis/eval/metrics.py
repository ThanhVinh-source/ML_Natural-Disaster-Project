"""This step scores the predictions of all models in the same way, which:
  - Choose the best setting (epochs, C values) from the cross-validation predictions (pick_best from cv_predict)
  - Compare each model with the labels and with always saying "informative" (informative_report)
  - See if a model handles posts where text and image disagree (group_report)
  - Check if the probabilities can be trusted (calibration_error)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def to_pred(proba):
    """Turn probabilities into predicted classes.
    - Informative (one number per row): 1 if the probability is 0.5 or higher, else 0
    - Severity (three numbers per row): the class with the highest probabilituy (0 = little/none, 1 = mild, 2 = severe).
    """
    proba = np.asarray(proba)
    return proba.argmax(axis=1) if proba.ndim == 2 else (proba >= 0.5).astype(int)


def macro_f1(y, proba):
    return f1_score(np.asarray(y).astype(int), to_pred(proba), average="macro")


def calibration_error(y, proba, n_bins=15):
    """Expected calibration error of the predicted class"""
    proba = np.asarray(proba, dtype=float)
    if proba.ndim == 1:
        proba = np.column_stack([1 - proba, proba])
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == np.asarray(y).astype(int)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return sum((bins == b).mean() * abs(correct[bins == b].mean() - conf[bins == b].mean())
               for b in np.unique(bins))


def pick_best(df, candidates, names, label):
    """Print Macro-F1 per event for each setting; return the index of the best one

    candidates: the list returned by cv_predict (one array per setting)
    names: the name of each setting, e.g. epochs 1-6 or the C values
    label: the label column to score against, for ex, "y_image"
    """
    rows = {}
    for name, proba in zip(names, candidates):
        row = {event: macro_f1(df.loc[mask, label], proba[mask.to_numpy()])
               for event, mask in ((e, df["event"] == e) for e in sorted(df["event"].unique()))}
        rows[name] = {**row, "ALL": macro_f1(df[label], proba)}
    table = pd.DataFrame(rows).T
    print(table.round(3).to_string())
    return int(table["ALL"].to_numpy().argmax())


def informative_report(df, p):
    """Scores of probability of being informative against y_text, y_image and y_info"""
    pred, rows = to_pred(p), {}
    for label in ["y_text", "y_image", "y_info"]:
        y = df[label].to_numpy()
        rows[label] = {
            "n": len(y),
            "macro_f1": f1_score(y, pred, average="macro"),
            "f1": f1_score(y, pred),
            "f1_always_yes": 2 * y.mean() / (1 + y.mean()),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "calibration_error": calibration_error(y, p),
        }
    return pd.DataFrame(rows).T.round(3)


def group_report(df, p):
    """Share predicted informative for each text/image label combination"""
    names = {(1, 1): "both", (1, 0): "text only", (0, 1): "image only", (0, 0): "none"}
    group = [names[pair] for pair in zip(df["y_text"], df["y_image"])]
    table = pd.DataFrame({"group": group, "said_informative": to_pred(p)})
    return (table.groupby("group")["said_informative"].agg(["size", "mean"])
            .reindex(names.values()).round(3))