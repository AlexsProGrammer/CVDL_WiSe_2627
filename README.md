# CVDL_WiSe_2627
LMU Praktikum CV&DL Group Project 


# Tools

| Tool | Desc | Notes |
|---|---|---|
| Nextcloud | FileShare | alles was nicht getracked werden muss bzw >10MB ist |
| GitHub | Codebase | |
| Discord | Communication | Questions, Features, Graphics of Training, ... |
| MLFlow | Weigths & Biases | Speicher/Management/Vergleich von Model durchläufen |


# Workflow

1. Clone Repo localy
2. Select Branch (Never work on main, always check that you are on the correct Branch)
3. Implement Feature by hand
4. Commit regularly to the branch (Do this when ever a small feature is working)
5. Only if features are tested and working push to main 


# General

- Create running simple 3 CNN baseline end of Week 1 (over fitted model)
  - this is to compare later builds with a base line
  - this also can be used to create something for the 2 page docs
  - test for our data loader and pipeline to check if everything works like intended
- Evaluation Metric (Accuracy/Macro-F1 Score/IoU)
- Lock Train/Val/Test Splits
  - use fixed seed
  - this is needed so we can compare the individual models versions to each other
  

# Python venv

Linux (ask LLM for Win/Mac):
```bash
python3 -m venv .venv
source .venv/bin/activate
which python
deactivate
```

```bash
pip install -r requirements.txt
```


# Repo Structure

```
cvdl_wise_2627/
├── .gitignore                 # Verify data/, weights/, mlruns/, .venv/, *.pt, *.zip are ignored
├── README.md                  # Quickstart setup + Git branch rules + dataset download URLs
├── requirements.txt           # Pinned core packages (torch, torchvision, pandas, scikit-learn, tqdm, mlflow, pillow)
├── MLFlow_Integration.md      # MLFlow Guide
├── inference.py               # Provided evaluation harness (kept intact)
├── data/
│   ├── train/                 # Training data (Imgs and Labels.csv)
│   ├── val_internal/          # Validation data (Imgs and Labels.csv)
│   ├── val_official/          # Validation data (Imgs and Labels.csv)
├── scripts/
│   ├── inspect_val.py         # Validation EDA script
│   ├── build_dataset.py       # Raw downloads -> dataset_v1 + dataset_mini
│   └── train.py               # Unified training & MLflow runner
├── src/
│   ├── __init__.py
│   ├── dataset.py             # Dataset + DataLoader
│   ├── detector.py            # Largest cat/dog bbox crop
│   ├── pipeline.py            # Combines detector + classifier + reject logic
│   ├── xai.py                 # Grad-CAM & saliency plots
│   └── models/
│       ├── __init__.py
│       ├── scratch_cnn.py     # Mandatory from-scratch baseline
│       └── backbone.py        # Pretrained ResNet/ConvNeXt wrappers
└── report/                    # Optional: unpacked LaTeX template for collaborative writing
```


# Data Sources

Oxford-IIIT Pet: 
https://www.robots.ox.ac.uk/~vgg/data/pets/

Stanford Dogs: 
https://vision.stanford.edu/aditya86/ImageNetDogs/main.html

Tsinghua Dogs: 
https://cg.cs.tsinghua.edu.cn/ThuDogs/

CatBreedsRefined-7k: 
https://www.kaggle.com/datasets/doctrinek/catbreedsrefined-7k

70 Dog Breeds-Image Data Set: 
https://www.kaggle.com/datasets/gpiosenka/70-dog-breedsimage-data-set

133 Dog breed image detection ViT: 
https://s3-us-west-1.amazonaws.com/udacity-aind/dog-project/dogImages.zip

Images.cv Dalmatian Image Classification Dataset: 
https://images.cv/dataset/dalmatian-image-classification-dataset

Images.cv German shepherd Image Classification Dataset: 
https://images.cv/dataset/german-shepherd-image-classification-dataset

Images.cv Rottweiler Image Classification Dataset: 
https://images.cv/dataset/rottweiler-image-classification-dataset

Images.cv Abyssinian Image Classification Dataset: 
https://images.cv/dataset/abyssinian-image-classification-dataset

Images.cv Bengal Image Classification Dataset: 
https://images.cv/dataset/bengal-image-classification-dataset

Images.cv Birman Image Classification Dataset: 
https://images.cv/dataset/birman-image-classification-dataset

Images.cv Bombay Image Classification Dataset: 
https://images.cv/dataset/bombay-image-classification-dataset

Images.cv British shorthair Image Classification Dataset: 
https://images.cv/dataset/british-shorthair-image-classification-dataset

Images.cv Maine coon Image Classification Dataset: 
https://images.cv/dataset/maine-coon-image-classification-dataset

Images.cv Ragdoll Image Classification Dataset: 
https://images.cv/dataset/ragdoll-image-classification-dataset

Images.cv Sphynx Image Classification Dataset: 
https://images.cv/dataset/sphynx-image-classification-dataset

Images.cv Persian Image Classification Dataset: 
https://images.cv/dataset/persian-image-classification-dataset

Images.cv Siamese Image Classification Dataset: 
https://images.cv/dataset/siamese-image-classification-dataset


MS COCO 2017: 
https://cocodataset.org/#download

Animals-10: 
https://www.kaggle.com/datasets/alessiocorrado99/animals10

ImageNet-Sketch: 
https://github.com/HaohanWang/ImageNet-Sketch
