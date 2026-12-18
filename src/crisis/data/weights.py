"""Class weights for class-balanced losses."""
import pandas as pd


def class_weights(labels, n_classes):
    """Return inverse-frequency weights; missing labels are ignored."""
    labels = pd.Series(labels).dropna().astype(int)
    counts = labels.value_counts().reindex(range(n_classes), fill_value=0)
    if (counts == 0).any():
        raise ValueError(f"A class has no examples: {counts.to_dict()}")
    return (len(labels) / (n_classes * counts)).tolist()
