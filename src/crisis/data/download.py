"""Download CrisisMMD v2.0 into the Colab runtime.

Called at the top of every notebook. Safe to call many times: it checks the
files on disk and only fetches what is missing.

If the Drive backup <drive_dir>/data_cache/crisismmd_raw.tar exists, copy and extract it.
- Otherwise download from Hugging Face, then save that backup to Drive so the next session is fast.
Mount Google Drive before calling this with images, otherwise no backup is used.
"""
import glob
import os
import shutil
import subprocess

import pandas as pd
from huggingface_hub import snapshot_download

LABEL_PATTERNS = [
    "files_individual_events/*",
    "informative/*",
    "damage/*",
    "humanitarian/*",
]
N_EVENTS = 7
TAR_NAME = "crisismmd_raw.tar"


def backup_path(cfg):
    return os.path.join(cfg["drive_dir"], "data_cache", TAR_NAME)


def _event_files(root):
    return sorted(glob.glob(os.path.join(root, "files_individual_events", "*.tsv")))


def missing_images(root):
    """Image paths listed in the event TSVs that are not on disk."""
    tsvs = [pd.read_csv(f, sep="\t", usecols=["image_path"]) for f in _event_files(root)]
    paths = pd.concat(tsvs)["image_path"]
    return [p for p in paths if not os.path.exists(os.path.join(root, p))]


def is_complete(root, with_images=False):
    if len(_event_files(root)) != N_EVENTS:
        return False
    return not with_images or not missing_images(root)


def ensure_dataset(cfg, with_images=False):
    """Make sure the dataset is in cfg["data_dir"] and return that path.

    with_images=False: labels and tweet text only.
    with_images=True:  also the 18,082 images (Drive backup if present, else Hugging Face).
    """
    root = cfg["data_dir"]
    if is_complete(root, with_images):
        print("Dataset already present:", root)
        return root

    backup = backup_path(cfg)
    restored = with_images and os.path.exists(backup)
    if restored:
        print("Restoring from Drive backup:", backup)
        parent = os.path.dirname(root)
        os.makedirs(parent, exist_ok=True)
        local_tar = os.path.join(parent, TAR_NAME)
        shutil.copy(backup, local_tar)
        subprocess.run(["tar", "-xf", local_tar, "-C", parent], check=True)
        os.remove(local_tar)
    else:
        print("Downloading from Hugging Face:", cfg["hf_dataset"])
        snapshot_download(
            repo_id=cfg["hf_dataset"],
            repo_type="dataset",
            local_dir=root,
            allow_patterns=None if with_images else LABEL_PATTERNS,
        )

    # Check the files on disk instead of trusting the download or the backup.
    if not is_complete(root, with_images):
        hint = (f"The Drive backup looks broken: delete {backup} and run again."
                if restored else "Run the cell again to resume the download.")
        raise RuntimeError(f"Dataset incomplete in {root}. {hint}")
    if with_images and not restored:
        save_backup(cfg)
    print("Dataset ready:", root)
    return root


def save_backup(cfg):
    """Write data_dir as one .tar file to Drive."""
    root = cfg["data_dir"]
    backup = backup_path(cfg)
    if not os.path.isdir(os.path.dirname(backup)):
        print("Drive not mounted: backup skipped. Mount Drive, then call save_backup(cfg).")
        return
    if not is_complete(root, with_images=True):
        raise RuntimeError("Images are incomplete, so no backup was written.")
    print("Saving backup to Drive (one time, a few minutes):", backup)
    tmp = backup + ".tmp"
    subprocess.run(["tar", "-cf", tmp, "--exclude=.cache",
                    "-C", os.path.dirname(root), os.path.basename(root)], check=True)
    os.replace(tmp, backup)
    print("Backup saved. Before closing the session, check on Drive that the file is about 2 GB.")