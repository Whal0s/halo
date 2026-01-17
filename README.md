# halo
Threat Detection Hardware System For Visually Impaired Persons

## Python / PyTorch project structure

This repo uses a local virtual environment (`.venv/`) for Python dependencies and keeps datasets outside git under `data/`.

- **`.venv/`**: your local Python environment (installed packages). Not part of your project code.
- **`src/`**: the Python code you run (training, datasets, models).
- **`data/`**: datasets (images + COCO JSON). Not committed to git.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Expected COCO layout

```text
data/
  annotations/
    instances_train.json
  images/
    train/
      0001.jpg
      0002.jpg
```

### Run (dataset sanity check)

```bash
source .venv/bin/activate
python src/train.py
```

### Train (pretrained Faster R-CNN)

Roboflow COCO export example:

```bash
source .venv/bin/activate
python src/train.py --data-dir data/roboflow --ann train/_annotations.coco.json --images train --epochs 5 --batch-size 4
```

Quick smoke test (1 iteration, saves 1 checkpoint):

```bash
python src/train.py --data-dir data/roboflow --ann train/_annotations.coco.json --images train --limit 200 --batch-size 2 --dry-run
```
