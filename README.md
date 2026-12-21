# Staged Multimodal Disaster Information Retrieval (CrisisMMD v2.0)

> **Temporary README: team setup guide.**
> This version explains how our repo, Google Colab and Google Drive work together, and how to add your code.
> It will be replaced by the final project README later.

The project: a selective, cost-sensitive pipeline that filters informative disaster tweets with
TF-IDF + LR, DistilBERT, ResNet-18 and CLIP (routed by calibrated confidence), followed by a
class-balanced damage-severity stage. Details are in our project proposal.

---

## Contents

1. [Repository structure](#1-repository-structure)
2. [Where things live](#2-where-things-live)
3. [One-time setup](#3-one-time-setup)
4. [Every Colab session](#4-every-colab-session)
5. [Working with git](#5-working-with-git)
6. [Adding the data split code](#6-adding-the-data-split-code)
7. [Data](#7-data)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Repository structure

```
ML_Natural-Disaster-Project/
├── README.md                      # this file
├── pyproject.toml                 # makes src/crisis an installable package ("pip install -e .")
├── requirements.txt               # extra libraries (torch is preinstalled on Colab, so it is not listed)
├── .gitignore                     # keeps data, outputs, checkpoints, .parquet/.npy/.tar files out of git
├── .gitattributes                 # runs nbstripout: notebook outputs are removed when you commit
├── configs/
│   └── default.yaml               # shared settings: seed, paths, image size, label column names
├── notebooks/                     # one notebook per task, named NN_<task>.ipynb, one owner each
│   └── 00_setup_data.ipynb        # GPU check, setup, Drive, dataset download/restore, sanity check
├── src/crisis/                    # our Python package: all reusable code lives here, not in notebooks
│   ├── __init__.py                # marks the folder as a package (every subfolder has one too)
│   ├── data/
│   │   ├── download.py            # ensure_dataset(): labels from Hugging Face, images from the Drive backup
│   │   ├── dataset.py             # load_raw(), add_labels(), load_split()
│   │   ├── preprocess.py          # text cleaning and cross-event duplicate handling
│   │   ├── splits.py              # make_splits(), save_splits()
│   │   └── weights.py             # class weights from training labels
│   ├── models/                    # (empty for now) one file per model: TF-IDF + LR, DistilBERT, ResNet-18, CLIP
│   ├── routing/                   # (empty for now) routing policy and cost model
│   └── eval/                      # (empty for now) metrics: F1, Macro-F1, ECE
├── scripts/
│   └── make_splits.py             # rebuilds the split files with one command (uses dataset.py and splits.py)
├── reports/figures/               # final PNG figures for the poster and report
├── data/                          # local data only, ignored by git
└── outputs/                       # local outputs only, ignored by git
```

**Rule of thumb:** code that is reused, trains, predicts or computes a metric goes in `src/crisis/`.
Notebooks only call those functions, print tables and draw figures.


**About the `__init__.py` files:** they are empty on purpose. Do not delete them.

- An `__init__.py` marks a **folder** as a Python package, so its `.py` files can be imported:
  `from crisis.data.download import ensure_dataset` works because `src/crisis/` and
  `src/crisis/data/` each contain one.
- They need no content. An empty file is enough.
- Without them, `pip install -e .` (see `pyproject.toml`) does not find the package, and empty
  folders such as `models/`, `routing/` and `eval/` disappear from git (git does not store empty folders).
- **When you add a new folder with code under `src/crisis/`**, also add an empty `__init__.py`
  to it (for example `src/crisis/calibration/__init__.py`). Plain `.py` files need nothing extra.
- Folders outside `src/` (`notebooks/`, `configs/`, `scripts/`, `data/`) do not need one,
  because nothing is imported from them.

---

## 2. Where things live

| Place | What | How it is shared |
|---|---|---|
| **GitHub** (this repo) | Code, configs, notebooks (without outputs), final figures | `git push` / `git pull`, Pull Requests |
| **Google Drive** `ML_Natural Disaster Project/` | Dataset backup, split files, embeddings, predictions, checkpoints | Shared folder, added to everyone's *My Drive* |
| **Colab runtime** `/content/` | A clone of the repo and a copy of the dataset while you work | Temporary: **deleted when the runtime disconnects** |
| **Your laptop** | Editing code in VS Code, git | — |

The Colab runtime **cannot see your laptop**. Code in `src/` reaches Colab only through GitHub:
save → commit → push on your laptop, then cell 1 of the notebook pulls it.
The notebook itself is different: VS Code sends it to the runtime directly, so it runs without being pushed.

Google Drive (`cfg["drive_dir"]`):

```
MyDrive/ML_Natural Disaster Project/     # shortcut to the shared folder; the name must stay exactly like this
├── data_cache/
│   ├── crisismmd_raw.tar                # full dataset backup (~2 GB); do not move or delete
│   └── splits/                          # cfg["splits_dir"]: train.parquet, val.parquet, test.parquet
├── embeddings/                          # cached encoder outputs (.npy)
├── preds/                               # model predictions (.parquet)
└── checkpoints/                         # best model weights only (.pt)
```

Colab runtime:

```
/content/
├── ML_Natural-Disaster-Project/         # clone of this repo, updated by cell 1
├── data/CrisisMMD_v2/                   # cfg["data_dir"]: the dataset
│   ├── files_individual_events/         # 7 TSV files (one per event): one row per tweet–image pair, all labels
│   ├── data_image/<event>/<date>/       # 18,082 images (17,888 JPG + 194 PNG)
│   └── informative/ humanitarian/ damage/   # official CrisisMMD benchmark splits (we make our own event-based splits)
└── drive/MyDrive/                       # Google Drive, after drive.mount()
```

---

## 3. One-time setup

### 3.1 Laptop

You need VS Code with the **Python**, **Jupyter** and **Google Colab** extensions, git and Anaconda.

```bash
git clone https://github.com/ThanhVinh-source/ML_Natural-Disaster-Project.git
cd ML_Natural-Disaster-Project
conda create -n crisis python=3.11 -y
conda activate crisis
pip install nbstripout ipykernel
pip install -r requirements.txt
pip install -e .
nbstripout --install
```

- `pip install -e .` lets `from crisis...` imports work on your laptop too.
- `nbstripout --install` is required: without it, your commits would contain notebook outputs (tweet text, images, large plots).

### 3.2 Google Drive

1. Accept the share invitation for the folder `ML_Natural Disaster Project`.
2. Go to *Shared with me*, right-click the folder → **Organize → Add shortcut → My Drive**.
3. Do **not** rename the shortcut. The code expects `/content/drive/MyDrive/ML_Natural Disaster Project`.

Do not reorganise or delete files in the shared folder, especially `data_cache/crisismmd_raw.tar`.
Every file you upload counts against **your own** Drive storage.

---

## 4. Every Colab session

1. Open a notebook in VS Code.
2. Top right: **Select Kernel → Colab → New Colab Server**. Choose **GPU (T4)**.
   If asked for a runtime version, choose **2026.10** (Python 3.13), not *Latest*, so everyone runs the same library versions.
3. Run the **three starting cells** below. Every notebook begins with them, in this order
   (copy them from `notebooks/00_setup_data.ipynb` or from here).

**Cell 1: Setup** (code, libraries, config)

```python
import os, sys
BRANCH = "main"   # while you work on a feature branch, put its name here, e.g. "feature/data-split"
REPO_URL = "https://github.com/ThanhVinh-source/ML_Natural-Disaster-Project.git"
REPO = "/content/ML_Natural-Disaster-Project"

if not os.path.exists(REPO):
    !git clone -q {REPO_URL} {REPO}
!git -C {REPO} fetch -q origin
!git -C {REPO} checkout -q {BRANCH}
!git -C {REPO} pull -q origin {BRANCH}

!pip install -q -r {REPO}/requirements.txt
if f"{REPO}/src" not in sys.path:
    sys.path.insert(0, f"{REPO}/src")

import yaml, crisis
cfg = yaml.safe_load(open(f"{REPO}/configs/default.yaml"))
!git -C {REPO} log -1 --oneline
print("OK:", crisis.__file__, cfg["labels"])
```

Expected: the last commit of `BRANCH` (check that it is the one you just pushed), then `OK: /content/ML_Natural-Disaster-Project/src/crisis/__init__.py {...}`.

**Cell 2: Google Drive** (needed for splits, predictions and the image backup, so always before cell 3)

```python
from google.colab import drive
drive.mount("/content/drive")
DRIVE = cfg["drive_dir"]
!ls "{DRIVE}"
```

Expected: `checkpoints  data_cache  embeddings  preds`. Google asks you to allow Drive access in each new session.
The folder name contains spaces, so always put Drive paths in quotes in `!` commands: `"{DRIVE}/..."`.

**Cell 3: Data**

```python
from crisis.data.download import ensure_dataset
ensure_dataset(cfg)                        # labels and tweet text (seconds)
# ensure_dataset(cfg, with_images=True)    # also the 18,082 images, restored from the Drive backup (1–2 min)
```

| Message | Meaning |
|---|---|
| `Dataset already present` | The data is already in `/content` (for example after Restart). Nothing to do. |
| `Downloading from Hugging Face` → `Dataset ready` | Labels and text downloaded. |
| `Restoring from Drive backup` → `Dataset ready` | Images restored from `data_cache/crisismmd_raw.tar`. |
| `RuntimeError: Dataset incomplete` | Run the cell again. If it says the backup looks broken, tell the setup owner; do not delete the shared backup. |

**After you push new code:** rerun cell 1. If the changed module was already imported, click **Restart**
in the notebook toolbar, then rerun cells 1–3. Restart only restarts Python: the repo and the dataset in `/content` stay.
Do **not** use `%load_ext autoreload`: it fails on runtime 2026.10.

**Save results to Drive** (`{DRIVE}/preds/`, `{DRIVE}/checkpoints/`, …), never to the Colab disk: it is deleted when the runtime disconnects.

**When you are done:** disconnect the runtime (remove the Colab server in VS Code). A running GPU runtime keeps using compute units even when idle.

---

## 5. Working with git

Never commit directly to `main`: every change goes through a branch and a Pull Request.

1. **Start a task** (laptop):
   ```bash
   git checkout main
   git pull
   git checkout -b feature/<task>          # e.g. feature/data-split, feature/distilbert
   ```
2. **Write code** in `src/crisis/...` on your laptop and save it (**Cmd+S**).
3. **Commit and push** your branch:
   ```bash
   git add <files>
   git commit -m "<what you changed>"
   git push -u origin feature/<task>       # first push; later just: git push
   ```
4. **Run it in Colab:** in cell 1 set `BRANCH = "feature/<task>"` and rerun it (Restart first if the module was already imported).
   Check that cell 1 prints your latest commit.
5. **Notebooks:** create `notebooks/NN_<task>.ipynb`, start it with the three cells of section 4.
   Only the owner edits a notebook (two people editing one `.ipynb` gives merge conflicts that are hard to fix).
   Commit it like any file; nbstripout removes the outputs.
6. **Pull Request** on GitHub: **Compare & pull request** → base `main` ← your branch. Ask one teammate to review.
   In **Files changed**, check: no data, no `.parquet`/`.pt`, no tokens, notebooks without outputs.
   After approval: **Merge**, then **Delete branch**.
7. **Back to main:** `git checkout main && git pull` on your laptop, and `BRANCH = "main"` in your notebook.

Never commit data (`data/`, `*.parquet`, `*.tar`; the dataset license CC BY-NC-SA 4.0 does not allow redistribution),
checkpoints or arrays (`*.pt`, `*.npy`), notebook outputs, tokens or passwords. `.gitignore` blocks most of these.

---

## 6. Adding the data split code

For the data-split owner: how to move the split code you already wrote into this repo, so everyone loads
exactly the same splits with one line: `load_split("train", cfg)`.

### 6.1 Which code goes into which file

The files below already exist with empty functions (`raise NotImplementedError`) and TODO notes.
Replace the bodies with your code. **Keep the file names and function names**: `scripts/make_splits.py`
and every model notebook import them.

| Your code that… | File | Function |
|---|---|---|
| reads the 7 TSV files into one table and adds the `event` column | `src/crisis/data/dataset.py` | `load_raw(root)` |
| creates the labels `y_text`, `y_image`, `y_info` | `src/crisis/data/dataset.py` | `add_labels(df)` |
| cleans text and handles cross-event duplicates | `src/crisis/data/preprocess.py` | `add_clean_text()`, `drop_cross_event_duplicates()` |
| splits the rows into train / val / test by event | `src/crisis/data/splits.py` | `make_splits(df, cfg)` |
| writes the split files | `src/crisis/data/splits.py` | `save_splits(splits, out_dir)` |
| reads one split back (used by all other notebooks) | `src/crisis/data/dataset.py` | `load_split(name, cfg)` |
| runs everything with one command | `scripts/make_splits.py` | already written; change it only if your steps differ |
| statistics and plots of the splits (optional) | `notebooks/01_eda.ipynb` | — |
| the description of your split and columns | `README.md`, section 7 | — |

If your code is now in a notebook: move the functions into these `.py` files, and keep the notebook only for statistics and plots.

### 6.2 What each function takes and returns

```python
# src/crisis/data/dataset.py  (needs "import os" and "import pandas as pd" at the top)
def load_raw(root):
    """root = cfg["data_dir"]. Return one DataFrame with all rows of
    files_individual_events/*.tsv (one row per tweet-image pair) plus an "event" column."""

def add_labels(df):
    """Return df with y_text, y_image, y_info as int 0/1 (1 = informative),
    y_text from text_info, y_image from image_info, y_info = y_text OR y_image."""

def load_split(name, cfg):
    """name = "train", "val" or "test". Return the DataFrame of that split."""
    return pd.read_parquet(os.path.join(cfg["splits_dir"], f"{name}.parquet"))

# src/crisis/data/splits.py
def make_splits(df, cfg):
    """Return {"train": df_train, "val": df_val, "test": df_test}.
    Split by event and keep all images of a tweet_id in the same split."""

def save_splits(splits, out_dir):
    """Create out_dir if needed and write <out_dir>/<name>.parquet for each split."""
```

`scripts/make_splits.py` chains them: `save_splits(make_splits(add_labels(load_raw(data_dir)), cfg), out_dir)`.

### 6.3 Naming rules

| What | Rule | Example |
|---|---|---|
| Branch | `feature/<task>` | `feature/data-split` |
| Python files | lowercase with underscores, data code in `src/crisis/data/` | `preprocess.py` |
| Functions | lowercase with underscores; helpers used only inside one file start with `_` | `clean_text()`, `_read_event()` |
| Split files | exactly these names: `load_split` looks for them | `train.parquet`, `val.parquet`, `test.parquet` |
| Label columns | exactly these names: they are listed in `configs/default.yaml` | `y_text`, `y_image`, `y_info` |
| Notebook | `NN_<task>.ipynb` | `notebooks/01_eda.ipynb` |
| Imports | at the top of each file; put new libraries in `requirements.txt` | `import pandas as pd` |

### 6.4 Steps

1. Do the one-time setup (section 3).
2. Create your branch:
   ```bash
   git checkout main
   git pull
   git checkout -b feature/data-split
   ```
3. Fill in `src/crisis/data/dataset.py` and `src/crisis/data/splits.py` (sections 6.1–6.3). Update the docstrings if needed.
4. Test on your laptop, from the repo folder. Download the labels once into the git-ignored `data/` folder:
   ```bash
   python -c "import yaml; from crisis.data.download import ensure_dataset; cfg = yaml.safe_load(open('configs/default.yaml')); cfg['data_dir'] = 'data/CrisisMMD_v2'; ensure_dataset(cfg)"
   ```
   Build the splits into `data/splits` and check their size:
   ```bash
   python scripts/make_splits.py --data-dir data/CrisisMMD_v2 --out-dir data/splits
   ```
   ```bash
   python -c "import pandas as pd; print({n: pd.read_parquet(f'data/splits/{n}.parquet').shape for n in ['train', 'val', 'test']})"
   ```
   Or test in Colab: `BRANCH = "feature/data-split"`, run cells 1–3, then
   `!cd {REPO} && PYTHONPATH=src python scripts/make_splits.py --out-dir /content/splits_test`.
5. Fill in **Split method** and **Columns of the split files** in section 7 of this README.
6. Commit and push (add `scripts/make_splits.py`, `preprocess.py` or `requirements.txt` too if you changed or created them):
   ```bash
   git add src/crisis/data/dataset.py src/crisis/data/splits.py README.md
   git commit -m "Add event-based data split"
   git push -u origin feature/data-split
   ```
   The `.parquet` files are never committed (`.gitignore` blocks them).
7. Open a Pull Request **Data split** (section 5, step 6).
8. After the merge, the final files are written to Drive once (by you or the setup owner): in Colab with
   `BRANCH = "main"`, run cells 1–3, then
   ```python
   !cd {REPO} && PYTHONPATH=src python scripts/make_splits.py
   from crisis.data.dataset import load_split
   print(load_split("train", cfg).shape)
   ```
   Without `--out-dir` the script writes to `cfg["splits_dir"]` on the shared Drive. From then on, everyone uses `load_split`.

---

## 7. Data

- Source: [quanml0703/CrisisMMD_v2](https://huggingface.co/datasets/quanml0703/CrisisMMD_v2)
  (CC BY-NC-SA 4.0): 16,058 tweets and 18,082 images from 7 disasters in 2017.
- Download: `ensure_dataset(cfg)` from `src/crisis/data/download.py` gets the labels and tweet text.
  With `with_images=True` it also restores the images from the Drive backup `data_cache/crisismmd_raw.tar`,
  or downloads them from Hugging Face and creates that backup. Mount Google Drive first.
- Raw files: `files_individual_events/<event>_final_data.tsv`, one row per tweet–image pair. Main columns:
  `tweet_id`, `image_id`, `tweet_text`, `image_path`, `text_info`, `image_info`, `image_damage`
  (plus `*_conf` confidence columns and humanitarian categories `text_human`, `image_human`).
- Rows per event: hurricane_maria 4556, hurricane_irma 4504, hurricane_harvey 4434, california_wildfires 1589,
  mexico_earthquake 1380, srilanka_floods 1022, iraq_iran_earthquake 597.
  Text and image informativeness labels disagree on about 29.5% of the pairs.
- Split files: `{train,val,test}.parquet` in `ML_Natural Disaster Project/data_cache/splits/` on Google Drive (`cfg["splits_dir"]`).
  Regenerate them with `scripts/make_splits.py`.
- Load a split in any notebook (after the three starting cells):
  ```python
  from crisis.data.dataset import load_split
  train = load_split("train", cfg)
  ```

### Split method

- **Event-based:** entire disasters belong to a single split, so test events are unseen during training and tuning.
  - Train: `hurricane_harvey`, `hurricane_irma`, `california_wildfires`, `mexico_earthquake`
  - Validation (also used for calibration): `srilanka_floods`, `iraq_iran_earthquake`
  - Test: `hurricane_maria`
- These assignments are configured in `configs/default.yaml` under `split`; they are deterministic and do not use `seed`.
- Every image row for a `tweet_id` stays in the event's split.
- Rows whose cleaned tweet text occurs in multiple events are removed before splitting to prevent leakage. Repeated text within one event is retained.
- The final row counts depend on cross-event duplicate removal and are printed by `python scripts/make_splits.py` when the splits are generated.

### Columns of the split files

| Column | Type | Description |
|---|---|---|
| `tweet_id` | int64 | Tweet ID; a tweet may have several image rows. |
| `image_id` | str | Image ID, typically `<tweet_id>_<n>`. |
| `event` | str | Disaster name derived from the source TSV filename. |
| `tweet_text` | str | Original tweet text, for inspection. |
| `text_clean` | str | Cleaned text: URL/mention placeholders, retweet prefix removed, hashtag words retained. |
| `image_path` | str | Relative to the dataset root (`cfg["data_dir"]`). |
| `y_text` | int 0/1 | Text informativeness (1 = informative); target for text models. |
| `y_image` | int 0/1 | Image informativeness (1 = informative); target for image models. |
| `y_info` | int 0/1 | `y_text OR y_image`; target for CLIP and final pipeline evaluation. |
| `disagree` | int 0/1 | 1 when `y_text` and `y_image` differ; for analysis only, not a model input. |
| `severity` | nullable Int64 (0/1/2) | Little/no, mild or severe damage; NA where no severity label exists. |
| `text_info_conf`, `image_info_conf` | numeric | Annotator agreement confidence; analysis/optional filtering only. |

Class weights should be computed from the training split only with `crisis.data.weights.class_weights`.

### Prediction files (for calibration and routing)

Every informativeness model saves its predictions in **one file** on the shared Drive.
Calibration and the routing pipeline only read these files, so nobody has to rerun another person's model.

| Model | Trains on | File (`{cfg["drive_dir"]}/preds/...`) |
|---|---|---|
| TF-IDF + LR | `y_text` | `tfidf_lr.parquet` |
| DistilBERT | `y_text` | `distilbert.parquet` |
| ResNet-18 | `y_image` | `resnet18.parquet` |
| CLIP | `y_info` | `clip.parquet` |
| Final pipeline evaluation | `y_info` | — |

| Column | Type | Description |
|---|---|---|
| `tweet_id` | int64 | From the split file. |
| `image_id` | str | From the split file. One row per `image_id`. |
| `split` | str | `val` (used for calibration) and `test` (final results). `train` is optional. |
| `p` | float | P(informative), the probability of class 1. Raw model output, **not calibrated**: calibration is done once, the same way for every model. |
| `cost_ms` | float | Inference time per row in milliseconds (see below). |

Rules:

- Use exactly the rows returned by `load_split`: no filtering, no reordering needed.
  Text models repeat a tweet's `p` for each of its images.
- No label column: join with the split files on `tweet_id` and `image_id` to get `y_text`, `y_image`, `y_info`.
- Measure `cost_ms` the same way for every model: on a Colab **T4** runtime, run a few warm-up batches,
  time each batch of `predict_proba` with `time.perf_counter()` (call `torch.cuda.synchronize()` before reading
  the clock on GPU), and divide by the batch size. Write the device and batch size in your notebook.

Save (at the end of your model notebook, after the three starting cells):

```python
import os
import pandas as pd
from crisis.data.dataset import load_split

MODEL = "distilbert"   # tfidf_lr, distilbert, resnet18 or clip
rows = []
for split in ["val", "test"]:
    df = load_split(split, cfg)
    p = ...         # model.predict_proba(df): P(informative) per row
    cost_ms = ...   # measured inference time per row (ms)
    rows.append(pd.DataFrame({"tweet_id": df["tweet_id"], "image_id": df["image_id"],
                              "split": split, "p": p, "cost_ms": cost_ms}))
os.makedirs(f'{cfg["drive_dir"]}/preds', exist_ok=True)
pd.concat(rows, ignore_index=True).to_parquet(f'{cfg["drive_dir"]}/preds/{MODEL}.parquet', index=False)
```

Read and join with the labels:

```python
preds = pd.read_parquet(f'{cfg["drive_dir"]}/preds/distilbert.parquet')
test = load_split("test", cfg).merge(preds[preds["split"] == "test"], on=["tweet_id", "image_id"], validate="one_to_one")
```

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'crisis'` | Colab: run cell 1. Laptop: `conda activate crisis` and `pip install -e .` in the repo folder. |
| My changes in `src/` do not show up in Colab | Did you save **and** push? Is `BRANCH` in cell 1 your branch? Check the commit printed by cell 1, then Restart and rerun cells 1–3. |
| `%load_ext autoreload` raises an error | Do not use it on runtime 2026.10. Restart and rerun cell 1 instead. |
| `ls: cannot access '/content/drive/MyDrive/ML_Natural'` | Missing quotes: write `"{DRIVE}/..."` in `!` commands. |
| `No such file or directory: .../ML_Natural Disaster Project` | The Drive shortcut is missing or renamed (section 3.2), or cell 2 was not run. |
| `RuntimeError: Dataset incomplete` | Run cell 3 again. If it mentions a broken backup, contact the setup owner. |
| `FileNotFoundError: .../splits/train.parquet` | The split files are not on Drive yet (section 6.4, step 8), or cell 2 was not run. |
| `FileNotFoundError: configs/default.yaml` when running a script | Run it from the repo folder (`cd` into it first; in Colab `!cd {REPO} && ...`). |
| No GPU (`torch.cuda.is_available()` is `False`) | Create the Colab server with GPU (T4); check with `!nvidia-smi`. |
| `git pull` fails in cell 1 | Someone rewrote the branch history. Delete the clone with `!rm -rf {REPO}`, then rerun cell 1. |
