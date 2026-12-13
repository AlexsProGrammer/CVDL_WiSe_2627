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



### Wikipedia Common Images:

Bombay:
https://commons.wikimedia.org/wiki/File:BOMBAY_CAT.jpg
https://commons.wikimedia.org/wiki/File:AmericanBombayCat.JPG
https://commons.wikimedia.org/wiki/File:Stray_cat_on_a_street_in_Kandy.Identical_to_the_%27BOMBAY_CAT%27.jpg
https://commons.wikimedia.org/wiki/File:Trimming_der_Nageln.png
https://commons.wikimedia.org/wiki/File:Bombay_kedisi.jpg
https://commons.wikimedia.org/wiki/File:Close_up_of_a_black_domestic_cat.jpg
https://commons.wikimedia.org/wiki/File:Chat_bombay_sociable.jpg
https://commons.wikimedia.org/wiki/File:Gato_bombay.jpg
https://commons.wikimedia.org/wiki/File:Bombay_Katze_Ebene_of_Blue_Sinfonie.JPG
https://commons.wikimedia.org/wiki/File:Bombay_Cat_-_1_Year_Old.JPG
https://commons.wikimedia.org/wiki/File:Tuna_Chapa,_Brewing_Beer.jpg
https://commons.wikimedia.org/wiki/File:Tuna_Chapa,_In_a_Box.jpg
https://commons.wikimedia.org/wiki/File:Bombay_in_tree_(2021;_cropped_2024).jpg
https://commons.wikimedia.org/wiki/File:BOM_Melody_in_Black_of_Bagilis_(15672620572).jpg
https://commons.wikimedia.org/wiki/File:International_Cat_Show_in_Pozna%C5%84_(february_2017)_(Jane_Allen,_UK,_cat_judge)_(4).jpg
https://commons.wikimedia.org/wiki/File:Bombay_Pic_of_my_cat,_Dachi_(2019;_cropped_2025).jpg
https://commons.wikimedia.org/wiki/File:Abby_the_black_Bombay_cat.jpg
https://commons.wikimedia.org/wiki/File:Sophiebombay.jpg
https://commons.wikimedia.org/wiki/File:Midnight_(Bombay_cat).jpg
https://commons.wikimedia.org/wiki/File:Bombay_femelle.JPG
https://commons.wikimedia.org/wiki/File:American_Bombay_female_cat.jpg
https://commons.wikimedia.org/wiki/File:Bombay_Cat_-_Head.jpg
https://commons.wikimedia.org/wiki/File:Black_cat_and_cans_of_wet_cat_food.jpg
https://commons.wikimedia.org/wiki/File:Sable_Bombay_Cat_Rosie.jpg
https://commons.wikimedia.org/wiki/File:Bombay_Fond_Blanc.jpg
https://commons.wikimedia.org/wiki/File:Bombay_Katzen_of_Blue_Sinfonie.JPG
https://commons.wikimedia.org/wiki/File:Bombay_Katze_of_Blue_Sinfonie_1.JPG
https://commons.wikimedia.org/wiki/File:Bombay_pic.jpg
https://commons.wikimedia.org/wiki/File:Bombay_Pic_of_my_cat,_Dachi.jpg
https://commons.wikimedia.org/wiki/File:Bombay_cat.jpg
https://commons.wikimedia.org/wiki/File:Bombay_pic_trying_to_get_my_attention.jpg
https://commons.wikimedia.org/wiki/File:Shadow_the_Bombay_Cat.jpg
https://commons.wikimedia.org/wiki/File:Bombay_picture_of_my_Dachi_hiding_we_was.jpg
https://commons.wikimedia.org/wiki/File:Bombay-Katze-Kasimir.JPG
https://commons.wikimedia.org/wiki/File:Gato_bombay_de_perfil.jpg
https://commons.wikimedia.org/wiki/File:Gato_Bombay_Echado.JPG
https://commons.wikimedia.org/wiki/File:Bombay_in_tree.jpg
https://commons.wikimedia.org/wiki/File:Gato_Bombay_de_frente.jpg
https://commons.wikimedia.org/wiki/File:A_bombay_cat.jpg
https://commons.wikimedia.org/wiki/File:Bombay_picture_of_my_Dachi_and_sister.jpg
https://commons.wikimedia.org/wiki/File:Bombay_Pic_of_me_and_my_boy,_Dachi.jpg
https://commons.wikimedia.org/wiki/File:Bombay_Black_IMG_4431_Large.JPG
https://commons.wikimedia.org/wiki/File:Drippy_the_Cat.jpg
https://commons.wikimedia.org/wiki/File:BOM_Paragon_of_Beauty_Bagilis_(11321212324).jpg
https://commons.wikimedia.org/wiki/File:BOM_Paragon_of_Beauty_Bagilis_(11321117815).jpg
https://commons.wikimedia.org/wiki/File:BOM_Melody_in_Black_of_Bagilis_(15485581508).jpg
https://commons.wikimedia.org/wiki/File:BOM_Paragon_of_Beauty_Bagilis_(11321112855).jpg
https://commons.wikimedia.org/wiki/File:Gato_Pantera-Bombay.JPG
https://commons.wikimedia.org/wiki/File:BOM_Melody_in_Black_of_Bagilis_(15485644478).jpg
https://commons.wikimedia.org/wiki/File:BOM_Melody_in_Black_of_Bagilis_(15485158649).jpg
https://commons.wikimedia.org/wiki/File:BOM_Melody_in_Black_of_Bagilis_(15051671613).jpg


British Shorthair:
https://commons.wikimedia.org/wiki/File:My_British_Shorthair_cat_%F0%9F%90%88%E2%80%8D%E2%AC%9B.jpg
https://commons.wikimedia.org/wiki/File:Gray_British_Shorthair_with_closed_eyes_in_Dubai.jpg
https://commons.wikimedia.org/wiki/File:2024.10.04_Nurnberger_Lebkuchen_box_and_British_Shorthair_Cat_on_the_table.jpg
https://commons.wikimedia.org/wiki/File:British_Shorthair_Cat_2.jpg
https://commons.wikimedia.org/wiki/File:British_Shorthair_Cat_(4160021588).jpg
https://commons.wikimedia.org/wiki/File:British_Shorthair_Cat_(4160001954).jpg
https://commons.wikimedia.org/wiki/File:British_Shorthair_Cat_(4160004506).jpg
https://commons.wikimedia.org/wiki/File:British_Shorthair_Cat_(4160008702).jpg
https://commons.wikimedia.org/wiki/File:British_Shorthair._Female._18_months_old.jpg
https://commons.wikimedia.org/wiki/File:Female_British_Shorthair_cat_on_January_24,_2021.jpg
https://commons.wikimedia.org/wiki/File:Mystica_from_British_Empire_Cattery.jpg
https://commons.wikimedia.org/wiki/File:Poznan_Cat_Show,_Arena,_2014r_(British_shorthair).JPG
https://commons.wikimedia.org/wiki/File:A_female_British_Shorthair_cat_on_a_brown_sofa_resting.jpg


Sphynx:
https://commons.wikimedia.org/wiki/File:Cat_Sphynx._Kittens._img_11.jpg
https://commons.wikimedia.org/wiki/File:Cat_Sphynx._Kittens._img_20.jpg
https://commons.wikimedia.org/wiki/File:Cat_Sphynx._img_025.jpg
https://commons.wikimedia.org/wiki/File:1_adult_cat_Sphynx._img_047.jpg
https://commons.wikimedia.org/wiki/File:Sphynx_-_studio_portrait_photographs_of_cats.jpg
https://commons.wikimedia.org/wiki/File:20170604_Sphynx_cat_7984.jpg
https://commons.wikimedia.org/wiki/File:Sphynx_kittens.jpg
https://commons.wikimedia.org/wiki/File:Gato_Sphynx.jpg
https://commons.wikimedia.org/wiki/File:Cat_-_Sphynx._img_073.jpg
https://commons.wikimedia.org/wiki/File:Cat_-_Sphynx._img_036.jpg
https://commons.wikimedia.org/wiki/File:Sphynx_Cat.jpg
https://commons.wikimedia.org/wiki/File:Cat_-_Sphynx._img_095.jpg
https://commons.wikimedia.org/wiki/File:Sphynx_-_cat._img_008.jpg
https://commons.wikimedia.org/wiki/File:Cat_-_Sphynx._img_037.jpg
https://commons.wikimedia.org/wiki/File:1_adult_cat_Sphynx._img_002.jpg