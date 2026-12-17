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
python -m scripts.multi_train --run-slurm
```

### Train on LMU CIP (Slurm)

```bash
# Create log dir
mkdir -p runs/logs
# Install Python venv and all requirements.txt

# 1. Submit your training job to the cluster
sbatch scripts/train_job.sh --data-dir data/dataset_v2 --model mlp --epochs 20 --lr 1e-3 --mlflow --run-name scratch_v0 --use-detector --det-box-file boxes.csv

# 2. Check if your job is PENDING (PD) or RUNNING (R) and which node it got
squeue -u $USER

# 3. Watch live console output while logged in (Ctrl+C stops watching without killing the job)
tail -f slurm-<JOB_ID>.out

# 4. Cancel a job if you spot a bug early
scancel <JOB_ID>
```

### Seeds (for fair model comparison)

Every training run has random parts: weight initialisation, shuffling of the images, dropout (and augmentation later).
So the same model with the same settings gives a slightly different result every time.
A difference of ~0.5% between two models can just be this noise.

With `--seeds` you fix this randomness and train the same model several times:

```bash
# 3. Train one model with 3 seeds (= 3 runs), then compare models by the MEDIAN
python -m scripts.train --data-dir data/output/main --model resnet18 --epochs 80 --lr 1e-3 --batch-size 64 --seeds 0 1 2 --out-dir runs/resnet18
```

- The seed is just a fixed number you choose (not random). Same seed = same result again (reproducible).
- No `--seeds` flag = only seed 0 (old behaviour, but now reproducible).
- Output: one folder per seed (`runs/resnet18/seed_0/`, `seed_1/`, ...) + `runs/resnet18/seed_summary.csv` with the best epoch, Acc and Macro-F1 of every seed. The median and the range over the seeds are printed at the end.
- MLflow: every seed is its own run, named `<run-name>_seed<X>`.
- **Rule: everyone uses the same seeds (`--seeds 0 1 2`)** so the comparison between models is fair.
- If the difference between two models is smaller than the range between seeds, it is probably not a real improvement.
- Quick check that it works: VS Code config "Quick seed test (1 epoch, lenet, 2 seeds)".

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

```bash
python -m scripts.analyser_metadata --metadata-csv data/output/main/metadata.csv
```

#### Visulizer for Boxes

```bash
python -m scripts.det_boxes_visualizer --data-dir data/dataset_mini_v2/train --det-box-count 5
```