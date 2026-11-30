# Readme for scirpts


## Analyser EDA

```bash
# 1. Fast metadata & label check on a folder-structured dataset (e.g., Stanford Dogs)
python -m scripts.analyser_eda --data-dir data/raw/stanford_dogs --format folder

# 2. Check a CSV-based dataset (e.g., your official 142 validation images)
python -m scripts.analyser_eda --data-dir data/val_official --format csv --labels-csv data/val_official/labels.csv

# 3. Full pixel audit + contact sheet generation + unified export (e.g., Oxford Pets)
python -m scripts.analyser_eda --data-dir data/raw/oxford_iiit_pet/ --format prefix --check-images --unified_export --out-dir eda_output/oxford
```


## Build Dataset

```bash
# 1. Run Builder on unified exported datasets
python -m scripts.build_dataset --data-dir data/unified

# 2. Verify the new dataset
python -m scripts.analyser_eda --data-dir data/output/main/images --format csv --labels-csv data/output/main/train.csv --check-images
```