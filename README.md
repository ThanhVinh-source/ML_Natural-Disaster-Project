# ML Natural Disaster Project
# Staged Multimodal Disaster Information Retrieval (CrisisMMD v2.0)

Machine Learning II project, Group 12, University of Twente.

A selective, cost-sensitive pipeline: informativeness filtering with TF-IDF + LR,
DistilBERT, ResNet-18 and CLIP, routed by calibrated confidence, followed by
class-balanced damage-severity assessment on informative posts only.

## Repository structure

```
configs/default.yaml     seed, paths, label column names
notebooks/               one notebook per task (outputs are stripped on commit)
src/crisis/data/         dataset.py (loading, labels), splits.py (event-based splits)
src/crisis/models/       one file per model, common predict_proba() interface
src/crisis/routing/      routing policy and cost model
src/crisis/eval/         F1, Macro-F1, ECE, cost-performance curves
scripts/                 command-line entry points (e.g. make_splits.py)
reports/figures/         figures for the poster and report
data/, outputs/          local only, ignored by git
```

## Setup

### Local (once)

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

### Google Colab (every session)

Open a notebook in VS Code, choose **Select Kernel → Colab → New Colab Server** (GPU),
and run the setup cell from `notebooks/00_setup_data.ipynb`. The runtime cannot see
your local files: code in `src/` must be pushed to GitHub and pulled in Colab.

## Data

- Source: [quanml0703/CrisisMMD_v2](https://huggingface.co/datasets/quanml0703/CrisisMMD_v2)
  (CC BY-NC-SA 4.0). **Never commit data, `.parquet` files or model checkpoints.**
- Split files: `{train,val,test}.parquet` in `ML2_group12/data_cache/splits/` on Google Drive.
  Regenerate them with `scripts/make_splits.py`.
- Load a split in any notebook:
  ```python
  from crisis.data.dataset import load_split
  train = load_split("train", cfg)
  ```

### Split method

_TODO (data-split owner): which events are in train / val / test, how tweets with
several images are handled, seed, and the number of rows per split._

### Columns

| Column | Type | Description |
|---|---|---|
| `tweet_id` | int | _TODO_ |
| `image_id` | str | _TODO_ |
| `event` | str | _TODO_ |
| `tweet_text` | str | _TODO_ |
| `image_path` | str | relative to the dataset root |
| `y_text` | int 0/1 | text informativeness (TF-IDF, DistilBERT) |
| `y_image` | int 0/1 | image informativeness (ResNet-18) |
| `y_info` | int 0/1 | `y_text OR y_image` (CLIP, final pipeline evaluation) |

_TODO (data-split owner): add or correct columns so the table matches your files._

## Contributing

1. `git checkout main && git pull`
2. `git checkout -b feature/<short-name>`
3. Commit code under `src/`, notebooks under `notebooks/`. Shared logic belongs in `src/`, not in notebooks.
4. `git push -u origin feature/<short-name>`, then open a Pull Request into `main`.
5. Do not commit data, `.parquet`, `.pt`/`.ckpt`, tokens or notebook outputs
   (`nbstripout --install` removes outputs automatically).

### Task: data split (owner: _TODO_)

1. Create the branch `feature/data-split`.
2. Move your loading and label code into `src/crisis/data/dataset.py`
   (`load_raw`, `add_labels`, `load_split`). Keep the `load_split(name, cfg)` signature.
3. Move your split code into `src/crisis/data/splits.py` (`make_splits`, `save_splits`).
   Use `cfg["seed"]` and keep all images of one tweet in the same split.
4. Check that the script recreates your `.parquet` files:
   locally `python scripts/make_splits.py --data-dir <your CrisisMMD_v2 folder> --out-dir data/splits`
   (`data/` is git-ignored), or in Colab `PYTHONPATH=src python scripts/make_splits.py`.
5. Fill in **Split method** and **Columns** above (replace the _TODO_ lines).
6. Optional: a notebook `notebooks/01_data_split.ipynb` with split statistics
   (rows per event and split, label balance, text/image disagreement rate).
7. Open a Pull Request. Do not commit the `.parquet` files.