# Readme for scirpts

## Train

```bash
# 1. Normal local mode (fast debugging on dataset_mini)
python -m scripts.train --data-dir data/output/dataset_mini_v2 --model mlp --epochs 5 --out-dir runs/mini_test

# 2. MLflow VPS mode (full run on dataset_v1; warns and falls back if .env/venv isn't ready)
python -m scripts.train --data-dir data/output/dataset_v2 --model mlp --epochs 20 --mlflow --run-name scratch_v0

# 3. Run with detector
python -m scripts.train --data-dir data/output/dataset_v2 --model mlp --epochs 20 --use-detector --det-box-file boxes.csv

# 3. Multi Train
python -m scripts.multi_train
```

---

## Analyser EDA

```bash
# 1. Fast metadata & label check on a folder-structured dataset (e.g., Stanford Dogs)
python -m scripts.analyser_eda --data-dir data/raw/stanford_dogs --format folder

# 2. Check a CSV-based dataset (e.g., your official 142 test/validation images)
python -m scripts.analyser_eda --data-dir data/test_official --format csv --labels-csv data/test_official/labels.csv

# 3. Full pixel audit + contact sheet generation + unified export (e.g., Oxford Pets)
python -m scripts.analyser_eda --data-dir data/raw/oxford_iiit_pet/ --format prefix --check-images --unified_export --out-dir eda_output/oxford
```


## Build Dataset

```bash
# 1. Run Builder on unified exported datasets
python -m scripts.build_dataset --data-dir data/unified

# 2. Verify the new dataset
python -m scripts.analyser_eda --data-dir data/output/main/images --format csv --labels-csv data/output/main/train.csv --check-images

# 3. Print Summary of metadata.csv
python -m scripts.analyser_metadata --metadata-csv data/output/main/metadata.csv
```


#### data/unified

Each folder is created by running scripts.analyser_eda wit the --unified_export flag:
```
data/unified/
├── hierarchy.csv
├── oxford_pets/          # priority 1 (cleanest breed labels)
│   ├── 00001.jpg ...
│   └── labels.csv
├── stanford_dogs/        # priority 1
├── catbreeds_7k/         # priority 2
├── tsinghua_dogs/        # priority 2
├── dog_breeds_70/        # priority 3 (fills Dalmatian / Shepherd / Rottweiler)
├── coco_negatives/       # priority 1 (confounders for -1)
├── animals10_negatives/  # priority 2 (wildlife confounders for -1)
└── ...
```

hirachy.csv:
```
priority,folder_name,max_share
1,oxford_pets,1.0
1,stanford_dogs,1.0
1,coco_negatives,0.6
2,catbreeds_7k,1.0
2,tsinghua_dogs,1.0
2,animals10_negatives,0.4
3,dog_breeds_70,1.0
...
```

#### Analyse Metadata

```
python -m scripts.analyser_metadata --metadata-csv data/output/main/metadata.csv
```