# Readme for scirpts


## Analyser EDA

```bash
# 1. Fast metadata & label check on a folder-structured dataset (e.g., Stanford Dogs)
python scripts/analyser_eda.py --data-dir data/raw/stanford_dogs --format folder

# 2. Check a CSV-based dataset (e.g., your official 142 validation images)
python scripts/analyser_eda.py --data-dir data/val_official --format csv --labels-csv data/val_official/labels.csv

# 3. Full pixel audit + contact sheet generation (e.g., Oxford Pets)
python scripts/analyser_eda.py --data-dir data/raw/oxford_pets --format prefix --check-images --out-dir eda_output/oxford
```
