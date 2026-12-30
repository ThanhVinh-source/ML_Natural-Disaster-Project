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
6. [Data split](#6-data-split)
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
│   ├── 00_setup_data.ipynb        # GPU check, setup, Drive, dataset download/restore, sanity check
│   └── 01_data_split.ipynb        # builds the split files (only if missing), split statistics and checks
├── src/crisis/                    # our Python package: all reusable code lives here, not in notebooks
│   ├── __init__.py                # marks the folder as a package (every subfolder has one too)
│   ├── data/
│   │   ├── download.py            # ensure_dataset(): labels from Hugging Face, images from the Drive backup
│   │   ├── dataset.py             # load_raw(), add_labels(), load_split()
│   │   ├── folds.py               # [SHARED] cv_predict(): cross-validation by event, to choose settings and train the routing
│   │   ├── preprocess.py          # text cleaning and cross-event duplicate handling
│   │   ├── splits.py              # make_splits(), save_splits(): event-based split
│   │   └── weights.py             # class weights from training labels
│   ├── models/                    # (empty for now) one file per model: TF-IDF + LR, DistilBERT, ResNet-18, CLIP
│   ├── routing/                   # (empty for now) routing policy and cost model
│   └── eval/                      # [SHARED] used by every model, so that results are comparable
│       ├── metrics.py             # [SHARED] pick_best(), informative_report(), group_report(), calibration_error()
│       └── preds.py               # [SHARED] save_preds(): predictions to Drive; measure_cost_ms(): ms per row
├── scripts/
│   └── make_splits.py             # rebuilds the split files with one command (see section 6.3)
├── reports/figures/               # final PNG figures for the poster and report
├── data/                          # local data only, ignored by git
└── outputs/                       # local outputs only, ignored by git
```

**Files marked `[SHARED]` are used by every model.** Import them instead of writing your own version,
so that all models are trained, scored and saved in the same way. If you need to change one, tell the team
first and open a Pull Request, because the change affects everyone's results.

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
| **Google Drive** `ML_Natural Disaster Project/` | Dataset backup, split files, embeddings, predictions, checkpoints, figures | Shared folder, added to everyone's *My Drive* |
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
├── preds/                               # model predictions, one file per model (section 7)
├── checkpoints/                         # best model weights only (.pt)
└── figures/                             # figures saved from Colab; copy final ones to reports/figures/
```

Colab runtime:

```
/content/
├── ML_Natural-Disaster-Project/         # clone of this repo, updated by cell 1
├── data/CrisisMMD_v2/                   # cfg["data_dir"]: the dataset
│   ├── files_individual_events/         # 7 TSV files (one per event): one row per tweet–image pair, all labels
│   ├── data_image/<event>/<date>/       # 18,082 images (17,888 JPG + 194 PNG)
│   └── informative/ humanitarian/ damage/   # official CrisisMMD benchmark splits (we use our own event-based split)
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
- In VS Code, choose the `crisis` environment for `.py` files (**Cmd+Shift+P → Python: Select Interpreter → crisis**),
  otherwise VS Code shows false "import could not be resolved" warnings.

### 3.2 Google Drive

1. Accept the share invitation for the folder `ML_Natural Disaster Project`.
2. Go to *Shared with me*, right-click the folder → **Organize → Add shortcut → My Drive**.
3. Do **not** rename the shortcut. The code expects `/content/drive/MyDrive/ML_Natural Disaster Project`.

Do not reorganise or delete files in the shared folder, especially `data_cache/crisismmd_raw.tar` and `data_cache/splits/`.
Every file you upload counts against **your own** Drive storage.

---

## 4. Every Colab session

1. Open a notebook in VS Code.
2. Top right: **Select Kernel → Colab → New Colab Server**. Choose **GPU (T4)** for model training
   (CPU is enough for TF-IDF + LR and for notebooks 00 and 01).
   If asked for a runtime version, choose **2026.10** (Python 3.13), not *Latest*, so everyone runs the same library versions.
3. Run the **three starting cells** below. Every notebook begins with them, in this order. Copy them from here:
   notebooks 00 and 01 use an older cell 1 without `BRANCH`, which only works on `main`.

**Cell 1: Setup** (code, libraries, config)

```python
import os, sys
BRANCH = "main"   # while you work on a feature branch, put its name here, e.g. "feature/distilbert"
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

**Cell 2: Google Drive** (needed for the splits, predictions and the image backup, so always before cell 3)

```python
from google.colab import drive
drive.mount("/content/drive")
DRIVE = cfg["drive_dir"]
!ls "{DRIVE}"
```

Expected: `checkpoints  data_cache  embeddings  figures  preds`. Google asks you to allow Drive access in each new session.
The folder name contains spaces, so always put Drive paths in quotes in `!` commands: `"{DRIVE}/..."`.

**Cell 3: Data**

```python
from crisis.data.download import ensure_dataset
ensure_dataset(cfg)                        # labels and tweet text (seconds)
# ensure_dataset(cfg, with_images=True)    # image notebooks: also the 18,082 images from the Drive backup (1–2 min)
```

Text notebooks only need the split files, which already contain the tweet text; cell 3 is kept for consistency (it takes seconds).
Image notebooks (ResNet-18, CLIP) need `with_images=True`: the split files only store `image_path`.

| Message | Meaning |
|---|---|
| `Dataset already present` | The data is already in `/content` (for example after Restart). Nothing to do. |
| `Downloading from Hugging Face` → `Dataset ready` | Labels and text downloaded. |
| `Restoring from Drive backup` → `Dataset ready` | Images restored from `data_cache/crisismmd_raw.tar`. |
| `RuntimeError: Dataset incomplete` | Run the cell again. If it says the backup looks broken, tell the setup owner; do not delete the shared backup. |

**After you push new code:** rerun cell 1. If the changed module was already imported, click **Restart**
in the notebook toolbar, then rerun cells 1–3. Restart only restarts Python: the repo and the dataset in `/content` stay.
Do **not** use `%load_ext autoreload`: it fails on runtime 2026.10.

**Save results to Drive** (`{DRIVE}/preds/`, `{DRIVE}/checkpoints/`, `{DRIVE}/figures/`, …), never to the Colab disk:
it is deleted when the runtime disconnects. Create a folder before the first save: `os.makedirs(f"{DRIVE}/figures", exist_ok=True)`.

**When you are done:** disconnect the runtime (remove the Colab server in VS Code). A running GPU runtime keeps using compute units even when idle.

---

## 5. Working with git

Never commit directly to `main`: every change goes through a branch and a Pull Request.

1. **Start a task** (laptop):
   ```bash
   git checkout main
   git pull
   git checkout -b feature/<task>          # e.g. feature/tfidf-lr, feature/distilbert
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
7. **Back to main** on your laptop, and set `BRANCH = "main"` in your notebook:
   ```bash
   git checkout main
   git pull
   git branch -d feature/<task>
   ```

To bring another branch into `main`, always use a Pull Request. The VS Code button *Pull from…* only updates the same branch;
on a different branch it stops with "divergent branches".

### Naming rules

| What | Rule | Example |
|---|---|---|
| Branch | `feature/<task>` | `feature/distilbert` |
| Notebook | `NN_<task>.ipynb`, next free number | `02_tfidf_lr.ipynb`, `03_distilbert.ipynb`, `04_resnet18.ipynb`, `05_clip.ipynb` |
| Python files | lowercase with underscores, in the matching folder of `src/crisis/` | `src/crisis/models/tfidf_lr.py` |
| Functions | lowercase with underscores; helpers used only inside one file start with `_` | `predict_proba()`, `_tokenize()` |
| Label columns | exactly these names, listed in `configs/default.yaml` | `y_text`, `y_image`, `y_info` |
| Prediction files | `preds/<model_name>.parquet` (section 7) | `preds/tfidf_lr.parquet` |
| Imports | at the top of each file; put new libraries in `requirements.txt` | `import pandas as pd` |

Never commit data (`data/`, `*.parquet`, `*.tar`; the dataset license CC BY-NC-SA 4.0 does not allow redistribution),
checkpoints or arrays (`*.pt`, `*.npy`), notebook outputs, tokens or passwords. `.gitignore` blocks most of these.

---

## 6. Data split

The split is done (PR #1). Everyone loads the **same three files** from Drive with `load_split`; nobody makes their own split.

### 6.1 How it works

```
files_individual_events/*.tsv   18,082 tweet–image pairs
  │  load_raw()      dataset.py    one table, "event" column added, 10 raw columns kept
  │  add_labels()    dataset.py    y_text, y_image, y_info, disagree, severity
  │  make_splits()   splits.py     text_clean added, 18 rows whose text appears in 2+ events dropped, split by event
  │  save_splits()   splits.py     train / val / test.parquet written to cfg["splits_dir"] on Drive
  ▼
load_split("train", cfg)           what every model notebook calls
```

| File | What it does |
|---|---|
| `scripts/make_splits.py` | Runs the four steps above with one command. |
| `src/crisis/data/dataset.py` | `load_raw(root)` reads the 7 TSVs; `add_labels(df)` builds the label columns; `load_split(name, cfg)` reads `train`, `val` or `test` from Drive. |
| `src/crisis/data/preprocess.py` | `clean_text()` removes the `RT @user:` prefix, replaces links with `<url>` and mentions with `<user>`, keeps hashtag words (`#HurricaneMaria` → `Hurricane Maria`). `drop_cross_event_duplicates()` removes text that occurs in more than one event, so a model cannot memorise a training tweet that reappears in test. `find_missing_images()` is a helper (not used yet). |
| `src/crisis/data/splits.py` | `DEFAULT_SPLIT` lists the events per split. `make_splits()` checks that event names are valid, no event and no `tweet_id` is in two splits, and prints statistics per split. `save_splits()` writes the files. |
| `src/crisis/data/weights.py` | `class_weights(labels, n_classes)`: inverse-frequency weights for class-balanced losses; NA labels are ignored. |
| `notebooks/01_data_split.ipynb` | Builds the files **only if they are missing** (`REBUILD = False`), shows statistics, checks for overlap, saves a label-balance figure to `{DRIVE}/figures/`. |

### 6.2 Using the splits

After the three starting cells:

```python
from crisis.data.dataset import load_split
train, val, test = (load_split(name, cfg) for name in ("train", "val", "test"))
```

- **Choose settings** (epochs, C values) with `cv_predict` on `train`, calibrate on `val`, and use `test` only for final results.
- **Text models** use `text_clean` (or `tweet_text`, the raw text); write in your notebook which one.
- **Image models** open `os.path.join(cfg["data_dir"], row.image_path)` after `ensure_dataset(cfg, with_images=True)`.
- **Class-balanced losses** (severity stage): compute weights on the training split only:
  ```python
  from crisis.data.weights import class_weights
  w = class_weights(train["severity"], 3)    # about [2.06, 1.53, 0.54] for little/none, mild, severe
  ```

### 6.3 Changing the split

The split files are created **once**. Do not rerun `scripts/make_splits.py`, and do not set `REBUILD = True` in
`01_data_split.ipynb`, unless the split logic changes: it overwrites the files for the whole team.

If the split logic must change:

1. The data-split owner changes the code on a branch and opens a Pull Request.
   To test without touching Drive, build the files into the git-ignored `data/` folder on the laptop:
   ```bash
   python -c "import yaml; from crisis.data.download import ensure_dataset; cfg = yaml.safe_load(open('configs/default.yaml')); cfg['data_dir'] = 'data/CrisisMMD_v2'; ensure_dataset(cfg)"
   ```
   ```bash
   python scripts/make_splits.py --data-dir data/CrisisMMD_v2 --out-dir data/splits
   ```
2. After the merge, the data-split owner rebuilds the files on Drive once: in Colab with `BRANCH = "main"`, run cells 1–3, then
   ```python
   !cd {REPO} && PYTHONPATH=src python scripts/make_splits.py
   ```
3. Tell the team: every model trained on the old split and every file in `preds/` must be redone.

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
- Split files: `{train,val,test}.parquet` in `ML_Natural Disaster Project/data_cache/splits/` on Google Drive (`cfg["splits_dir"]`),
  created once (section 6.3). Load them with `load_split` (section 6.2).

### Split method

- **Event-based:** entire disasters belong to a single split, so test events are unseen during training and tuning.
  - Train: `hurricane_harvey`, `hurricane_irma`, `california_wildfires`, `mexico_earthquake`
  - Validation (also used for calibration): `srilanka_floods`, `iraq_iran_earthquake`
  - Test: `hurricane_maria`
- These assignments are defined in `DEFAULT_SPLIT` in `src/crisis/data/splits.py` (a `split:` section in
  `configs/default.yaml` would override them). They are deterministic and do not use `seed`.
- Every image row for a `tweet_id` stays in the event's split.
- Rows whose cleaned tweet text occurs in multiple events are removed before splitting to prevent leakage
  (18 rows, 2 of them in test). Repeated text within one event is retained.

| Split | Rows | Tweets | Share `y_info` = 1 | Share `disagree` = 1 | Severity little/none · mild · severe |
|---|---|---|---|---|---|
| train | 11,892 | 10,722 | 0.81 | 0.31 | 386 · 522 · 1,482 |
| val | 1,618 | 1,325 | 0.55 | 0.16 | 9 · 41 · 218 |
| test | 4,554 | 3,993 | 0.72 | 0.32 | 80 · 273 · 509 |

Keep in mind: the validation events have a much lower share of informative posts than train and test, and only
9 *little/none* severity examples, which is too few to tune the severity stage on.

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
| `split` | str | `train` (cross-validated predictions from `cv_predict`, used to train the routing), `val` (used for calibration) and `test` (final results). |
| `p` | float | P(informative), the probability of class 1. **Not calibrated**: calibration is done once, the same way for every model. |
| `p0`, `p1`, `p2` | float | Severity models only, instead of `p`: probability of little/none, mild and severe damage. |
| `cost_ms` | float | Inference time per row in milliseconds (see below). |

Rules:

- Use exactly the rows returned by `load_split`: no filtering, no reordering needed.
  Text models repeat a tweet's `p` for each of its images.
- No label column: join with the split files on `tweet_id` and `image_id` to get `y_text`, `y_image`, `y_info`.
- `train` predictions must come from `cv_predict`, never from a model predicting its own training rows.
- Measure `cost_ms` with `measure_cost_ms` on a Colab **T4** runtime, from the raw text or image file to the probability.
  Write the device and batch size in your notebook.

Choose the setting and save (in your model notebook, after the three starting cells):

```python
from crisis.data.dataset import load_split
from crisis.data.folds import cv_predict
from crisis.eval.metrics import pick_best
from crisis.eval.preds import measure_cost_ms, save_preds

train, val, test = (load_split(name, cfg) for name in ("train", "val", "test"))

# train_and_predict(train_df, heldout_df) is written for each model (see folds.py)
candidates = cv_predict(train, train_and_predict)               # one array per setting
best = pick_best(train, candidates, names, "y_image")           # names: your settings; use your model's label

# retrain on all of train with the best setting, then predict val and test
p_val, p_test = ..., ...
cost_ms = measure_cost_ms(predict, test)                        # predict(batch_df) returns the probabilities

save_preds("resnet18", {"train": (train, candidates[best]),
                        "val": (val, p_val),
                        "test": (test, p_test)}, cost_ms, cfg)
```

Read and join with the labels:

```python
import pandas as pd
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
| `FileNotFoundError: .../splits/train.parquet` | Cell 2 was not run, or the split files were moved or deleted on Drive (tell the data-split owner, section 6.3). |
| `FileNotFoundError: .../data_image/...` | Image notebooks need `ensure_dataset(cfg, with_images=True)` in cell 3. |
| `FileNotFoundError: configs/default.yaml` when running a script | Run it from the repo folder (`cd` into it first; in Colab `!cd {REPO} && ...`). |
| `fatal: Need to specify how to reconcile divergent branches` | You pulled another branch into yours. Nothing changed; merge through a Pull Request instead (section 5). |
| No GPU (`torch.cuda.is_available()` is `False`, or `nvidia-smi: command not found`) | Create the Colab server with GPU (T4). |
| `git pull` fails in cell 1 | Someone rewrote the branch history. Delete the clone with `!rm -rf {REPO}`, then rerun cell 1. |
