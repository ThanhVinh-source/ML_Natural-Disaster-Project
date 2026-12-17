"""Load CrisisMMD v2.0 and build the label columns.

Owner: <data-split owner>

TODO (data-split owner) - put your loading/label code here:
- load_raw(root): read files_individual_events/*.tsv into one DataFrame, add an "event" column.
- add_labels(df): add y_text, y_image, y_info as int 0/1 (1 = informative),
  with y_info = y_text OR y_image.
- load_split(name, cfg): read <cfg["splits_dir"]>/<name>.parquet.
  All model notebooks use this function, so please keep its name and signature.
"""


def load_raw(root):
    raise NotImplementedError


def add_labels(df):
    raise NotImplementedError


def load_split(name, cfg):
    raise NotImplementedError