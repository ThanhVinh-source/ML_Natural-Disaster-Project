"""Download CrisisMMD v2.0 into the Colab runtime.

Called from the setup cell at the top of every notebook.
"""
import os

from huggingface_hub import snapshot_download

LABEL_PATTERNS = [
    "files_individual_events/*",
    "informative/*",
    "damage/*",
    "humanitarian/*",
]


def ensure_dataset(cfg, with_images=False):
    """Make sure the dataset is in cfg["data_dir"] and return that path.

    with_images=False: labels and tweet text only (about 30 MB, seconds).
    with_images=True:  also the ~18k images (about 2 GB, a few minutes).
    """
    root = cfg["data_dir"]
    marker = os.path.join(root, ".done_images" if with_images else ".done_labels")
    if os.path.exists(marker):
        print("Dataset already present:", root)
        return root

    snapshot_download(
        repo_id=cfg["hf_dataset"],
        repo_type="dataset",
        local_dir=root,
        allow_patterns=None if with_images else LABEL_PATTERNS,
    )

    # Markers are written only after a complete download, so an interrupted
    # download is simply resumed on the next call.
    open(marker, "w").close()
    if with_images:
        open(os.path.join(root, ".done_labels"), "w").close()
    print("Dataset ready:", root)
    return root