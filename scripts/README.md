# Readme for scirpts

## Train

```bash
# 1. Normal local mode (fast debugging on dataset_mini)
python -m scripts.train --data-dir data/output/dataset_mini_v3 --model mlp --epochs 5 --out-dir runs/mini_test

# 2. MLflow VPS mode (full run on dataset_v1; warns and falls back if .env/venv isn't ready)
python -m scripts.train --data-dir data/output/dataset_v3 --model mlp --epochs 20 --mlflow --run-name scratch_v0

# 3. Run with detector
python -m scripts.train --data-dir data/output/dataset_v3 --model mlp --epochs 20 --run-detector --detector yolo26x --det-box-file boxes.csv

# 4. Run with data augmentation (only the train images are changed at random, val stays the same)
python -m scripts.train --data-dir data/output/dataset_v3 --model mlp --epochs 20 --det-box-file boxes.csv --augment

# 5. Two separate models: one model only for cats, one only for dogs (boxes.csv needs the column cls, see below)
python -m scripts.train --data-dir data/output/dataset_v3 --model resnet18 --epochs 20 --det-box-file boxes.csv --species cat --out-dir runs/resnet18_cat
python -m scripts.train --data-dir data/output/dataset_v3 --model resnet18 --epochs 20 --det-box-file boxes.csv --species dog --out-dir runs/resnet18_dog

# 6. Compare the two separate models with the joint model on the same val images (run folders = --out-dir of the runs)
python -m scripts.compare_species_split --data-dir data/output/dataset_v3 --det-box-file boxes.csv --model resnet18 --joint-run runs/resnet18 --cat-run runs/resnet18_cat --dog-run runs/resnet18_dog --seeds 0

# 7. Multi Train
python -m scripts.multi_train --run-slurm

# Note for 5 and 6: the boxes csv needs the column cls (cat / dog = what the detector saw).
# Older boxes.csv files do not have it -> create the file again once with --run-detector (see 3.)
```

### Train on LMU CIP (Slurm)

```bash
# Create log dir
mkdir -p runs/logs
# Install Python venv and all requirements.txt

# 1. Submit your training job to the cluster
sbatch scripts/train_job.sh --data-dir data/dataset_v3 --model mlp --epochs 20 --lr 1e-3 --mlflow --run-name scratch_v0 --detector yolo26x --det-box-file boxes.csv

sbatch --time 26:00:00 scripts/train_job.sh --data-dir data/dataset_v3 --model convnext_tiny --epochs 80 --lr 1e-3 --mlflow --run-name convnext_tiny_e80_b32_lr3_dyolo26x_v0_s0 --detector yolo26x --det-box-file boxes.csv --experiment-name breed-classification-dyolo26x-0.15-dataset_v3-v0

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
python -m scripts.analyser_eda --data-dir data/raw/oxford_iiit_pet/ --format prefix --check-images --unified-export --out-dir eda_output/oxford
```


## Build Dataset

```bash
# 1. Run Builder on unified exported datasets
python -m scripts.build_dataset --data-dir data/unified

# 2. Verify the new dataset
python -m scripts.analyser_eda --data-dir data/output/main/train --format csv --labels-csv data/output/main/train/labels.csv --check-images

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

## Docs for Dataset Creation

#### Images.cv
Put all images from Images.cv dataset into one folder. You get a zip with a train, test and val folder. Here you have to put all the images into one folder.

Also each image.cs link has for one animal breed all the images. For easier loading with my analyser_eda i put all the combined images into one parent folder that i called Imagescv and all subfolders with the images in them I called after the breeds (use for breed names the offical ones from inference.py).

#### Wikipedia Common Images
Similar like Images.cv but with a little more work. Here I downloaded each img and put it in a folder with the breeds name. After which I put each of the subfolder in one parent folder, that i called wikipediacommonimages.

#### Pipeline to create a dataset

1. Analayse each dataset with the analyser_eda.py script. Here use the --unified-export flag to export dataset into a unified format. Some Datasets like oxford or imagescv use folders or prefixes for the breed names instead of a lables.csv file. But we need a format where a fodler has all animals inside them with a labels.csv with the correct labels and filename in it. Here it will export a folder called processed into eda_output/. This folder needs to be renamed, so it wont get overwritten by the next dataset. This step has to be repeated for all datasets.

    --format:

    folder: Stanford Dogs, Tsinghua Dogs, CatBreedsRefined, Animals-10, Images.cv, WikipediaCommonImages

    prefix: Oxford-IIIT

2. The analyser_eda.py script also has a --only-reject flag which exports images that are not in our breeds. Default (without this flag) it will export only images that are in our 20 breeds. But because we also need -1 images you need to use the --only-reject flag. This is applied to eg the oxford dataset to extract breeds that are not in our 20 breeds. And also for Animals-10 and MSCoco which has only -1 images in it. With this flag you also get a folder processed in eda_output/ with a labels.csv inside with -1 everywhere, rename it as well.

3. Next move all the unified renamed folders into eg data/unified/. Create in data/unified/ a text file you call hirachy.csv, edit it with a text editor (NOT Excel, because excel uses formating and we need raw csv). The hirachy.csv file has 3 columns priority,folder_name,max_share.

	priority: sets the priority which dataset should be used first to fill our 550 breed images. Here I sorted them after quality eg I trust oxford and standford that they have much higher quality images (this is only an assumption, every other dataset can be the same quality or even higher, but I trust the University ones more).

	folder_name: the exact folder name you used in the data/unified/ folder. This is important if the folder name is wrong the dataset wont be used.

	max_share: The amount that should be used. 1.0 means use all of the images out of this dataset. Normaly you can set them always to 1.0 cause most dataset dont have enought images to fill all available slots. But for -1 reject here we have to many images. Therefore here you have to set a max_share, eg mscoco has thousands of images, if you set mscoco to 1.0 all images will be random objects and no other animals or other cat or dog breeds are used. But check also the amount of possible images. Here check with analyser_eda how many images per breeds (it also shows non target breeds counts), so that we have enough share to fill the hole 1600 needed images. I would recommend to set the priority for oxford_negatives and animals-10 to 1 and have the share high. Set the priority of coco_negatives lower eg 2 and have the max_share at 1.0. This should allow that all most negatives are other breeds and animals, and only the rest of the space is filled by mscoco negatives. For a better feeling how many images we have in the different -1 catgories check the amount of images in the unified folders of the -1 categories.

	An example for hirachy.csv is in scirpts/README.md (above).

4. As soon as you have all your datasets unified (means images in one folder with a labels.csv in the same folder with all the labels for each image name), then you can use the build_dataset.py. This scirpt combines each of the unified datasets using the hirachy.csv file. It also checks the images for duplicates using 16x16 greyscale hash. It first loads all images, then checks for duplicates and removes them, then uses the priority and max_share to combine them in one dataset. At the end it exports it as a dataset_vX and a dataset_mini_vX in data/output/. These are the finished dataset in the big and small variant both with a train/ and val/ subfolder inside them. The newest feature I added is the --hqf flag which allow to use highest quality images first. Because i thought the higher resolutoin the better, cause after cropping the image gets smaller and the worst case would be to have cropped image with very low resolution. The second new feature is the --filter-small, this filters all images where both edges are smaller than 224px. Unfortunatly some images are only a 100 or 64px these are to low resolution to crop them with a box. This is also the reason why I added so many Wikipedia Common Images afterwards to fill in the gaps of images that where to small. I would recommend setting both --hqf and --filter-small flag to have the highest quality dataset possible.
