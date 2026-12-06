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