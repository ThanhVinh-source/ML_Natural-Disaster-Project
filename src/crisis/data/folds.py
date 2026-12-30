"""We have 4 events for training ("hurricane_harvey", "hurricane_irma", "california_wildfires","mexico_earthquake") in splitting step, so that we create 4 folds for cross-validation, with one event per fold"""
"""This step returns the cross-validation predictions, which help to choose the best setting (epochs, C values) for each model and also train the routing (when to stop, when to call another model)"""

import numpy as np

def cv_predict(df, train_and_predict):
    """Predict every row of df, using one fold per event.

    With 4 events, this runs 4 folds. In each fold:
      1. hold out one event (heldout_df) and keep the other three (train_df);
      2. call train_and_predict(train_df, heldout_df) to train and predict;
      3. put the predictions back at the rows of the held-out event.

    train_and_predict(train_df, heldout_df) is written for each model. It trains on train_df only, predicts heldout_df, and returns a list:

    The list holds the predictions of 1 model type (for ex, ResNet-18) in this fold. It contains one array per setting tried, for example:
    - ResNet-18, DistilBERT: one array per epoch (6 epochs --> 6 arrays)
    - TF-IDF, CLIP: one array per C value (5 C values --> 5 arrays)

    Each array holds the predictions of 1 setting (for ex, after epoch 3) for the whole heldout event. It contains one number per row (one image or text) of heldout_df, in the same order (1000 rows --> 1000 numbers).

    Each number is the prediction for 1 row (a tweet-image pair): the probability that it is informative, from 0 to 1. For severity there are 3 numbers per row, one per damage level.
    """
    events = df["event"].to_numpy()
    names = sorted(set(events))
    full = None
    for i, event in enumerate(names, 1):
        in_fold = events == event
        print(f"fold {i}/{len(names)}: predict {event} ({in_fold.sum()} rows)")
        parts = train_and_predict(df[~in_fold], df[in_fold])
        if full is None:
            full = [np.full((len(df), *np.shape(p)[1:]), np.nan) for p in parts]
        for target, part in zip(full, parts):
            target[in_fold] = part
    return full