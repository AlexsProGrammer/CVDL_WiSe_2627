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

GitAtharvaTaras cats:
https://github.com/AtharvaTaras/Cat-Breeds-Dataset

Kaggle cats:
https://www.kaggle.com/datasets/knucharat/pop-cats

Roboflow BombeyvsSiamese:
https://universe.roboflow.com/petfeeder/siamese-vs-bombay-yporg/dataset/1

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
https://commons.wikimedia.org/wiki/File:1_adult_cat_Sphynx._img_002.jpg
https://commons.wikimedia.org/wiki/File:1_adult_cat_Sphynx._img_047.jpg

Abyssinian:
https://commons.wikimedia.org/wiki/File:Abyssinian_06.jpg
https://commons.wikimedia.org/wiki/File:Abyssin.jpg
https://commons.wikimedia.org/wiki/File:Abyssinian_02.jpg
https://commons.wikimedia.org/wiki/File:Abyssinian_cat_01.jpg
https://commons.wikimedia.org/wiki/File:Link_Nyota_Ziko_Humu_(Heikki)-ABY_a-young_male_EX1_NOM.JPG
https://commons.wikimedia.org/wiki/File:Abyssinian_cat_ruddy_04.jpg
https://commons.wikimedia.org/wiki/File:Abyssinian_05.jpg
https://commons.wikimedia.org/wiki/File:GIP_Nebuankhet_Quetzalcoatl_(Sketsi).jpg
https://commons.wikimedia.org/wiki/File:Abessinier_sorrel_(2006;_cropped_2023).jpg
https://commons.wikimedia.org/wiki/File:Abyssinian_cat_03.jpg
https://commons.wikimedia.org/wiki/File:Copy_of_devilcat.JPG
https://commons.wikimedia.org/wiki/File:Abyssinian_cat_with_amber_eyes_and_fawn_coloration.jpg
https://commons.wikimedia.org/wiki/File:Kamee01.jpg
https://commons.wikimedia.org/wiki/File:Cats_1728.jpg
https://commons.wikimedia.org/wiki/File:Bonita_blue.jpg
https://commons.wikimedia.org/wiki/File:Abyssinian_cat_(10433565463).jpg
https://commons.wikimedia.org/wiki/File:Abysinian_cat_blue.jpg
https://commons.wikimedia.org/wiki/File:Redcheetah%27s_Aarre_ABY_o.jpg
https://commons.wikimedia.org/wiki/File:Sethos_sorrel.jpg
https://commons.wikimedia.org/wiki/File:Kucing_melihat_ke_atas_bj.jpg
https://commons.wikimedia.org/wiki/File:Jungle_kitty_(7360305096).jpg
https://commons.wikimedia.org/wiki/File:Poktori-1.jpg
https://commons.wikimedia.org/wiki/File:Ippa_makaa.JPG
https://commons.wikimedia.org/wiki/File:Exposition_FIF%C3%A9_Vitr%C3%A9_01.JPG
https://commons.wikimedia.org/wiki/File:Abessinier_sorrel(Laila).jpg
https://commons.wikimedia.org/wiki/File:Abyssinian_cat_-_Patricia_(cropped).jpg
https://commons.wikimedia.org/wiki/File:El_Cafra_Kalahar.jpg
https://commons.wikimedia.org/wiki/File:Kawaii_Dalila_(Tosca)_ABY_o.jpg
https://commons.wikimedia.org/wiki/File:RuddyAbyShow.jpg
https://commons.wikimedia.org/wiki/File:Loungin.jpg
https://commons.wikimedia.org/wiki/File:Abyssinian_cat.png
https://commons.wikimedia.org/wiki/File:Abyssinian_cat_ruddy_05.jpg
https://commons.wikimedia.org/wiki/File:Hackers._(12537310493)_(2014;_cropped_2025).jpg
https://commons.wikimedia.org/wiki/File:Fawn_Abyssinian_cat_no_background.png
https://commons.wikimedia.org/wiki/File:Fawn_Abyssinian_cat2_background.jpg
https://commons.wikimedia.org/wiki/File:Fawn_Abyssinian_cat.jpg
https://commons.wikimedia.org/wiki/File:Favourite_cat_(8668382226).jpg
https://commons.wikimedia.org/wiki/File:Abessinierkater1.jpg
https://commons.wikimedia.org/wiki/File:Abyssinian_cat_(8435140773).jpg
https://commons.wikimedia.org/wiki/File:Blue_Abyssinian_Cat_in_Tree.Idsfa_(2006;_cropped_2023).jpg
https://commons.wikimedia.org/wiki/File:Nele_Nena.jpg
https://commons.wikimedia.org/wiki/File:IMGc7205.jpg
https://commons.wikimedia.org/wiki/File:4_Abyssian_kittens.jpg
https://commons.wikimedia.org/wiki/File:Abykitten.jpg
https://commons.wikimedia.org/wiki/File:Cute_Cat_Wearing_A_Tie.jpg

Bengal:
https://commons.wikimedia.org/wiki/File:Bengal_-_4-24.jpg
https://commons.wikimedia.org/wiki/File:Bengal_Kittens.jpg
https://commons.wikimedia.org/wiki/File:Toby,_the_Bengal_(308453961).jpg
https://commons.wikimedia.org/wiki/File:Bengal_Fascination_Girl.jpg
https://commons.wikimedia.org/wiki/File:Canadianidol2.jpg
https://commons.wikimedia.org/wiki/File:Brown_Spotted_bengal_male_stud_from_the_Ramazan_Cattery_in_Spain.jpg
https://commons.wikimedia.org/wiki/File:IW,SGC_Ilendri_Minerva_BEN_n_22.JPG
https://commons.wikimedia.org/wiki/File:Charcoal_Bengal.jpg
https://commons.wikimedia.org/wiki/File:Esmeralda_MayaGold_BEN_n_22.JPG
https://commons.wikimedia.org/wiki/File:Cashmere.png
https://commons.wikimedia.org/wiki/File:Brown_spotted_tabby_bengal_cat_2.png
https://commons.wikimedia.org/wiki/File:Paintedcats_Red_Star_standing.jpg
https://commons.wikimedia.org/wiki/File:BengalCat-Hunter_Neighbour_Cutler_20180503_P1340924_(41916419311).jpg
https://commons.wikimedia.org/wiki/File:Seeing_Spots_(27697594034).jpg
https://commons.wikimedia.org/wiki/File:BengalCat_Stella.jpg
https://commons.wikimedia.org/wiki/File:Gogees_Captain_Janeway_sbt.jpg

Birman:
https://commons.wikimedia.org/wiki/File:Gattini.jpg
https://commons.wikimedia.org/wiki/File:Cuccioli-iside-2007-07.jpg
https://commons.wikimedia.org/wiki/File:Hp17-iside-cuccioli.jpg
https://commons.wikimedia.org/wiki/File:Koci%C4%99ta_birma%C5%84skie_w_hodowli_Aslan%27s_Bliss*PL.jpg
https://commons.wikimedia.org/wiki/File:Ma%C4%8Diatka.jpg
https://commons.wikimedia.org/wiki/File:Cuccioli-2007-01.jpg
https://commons.wikimedia.org/wiki/File:Birman_cat_with_kitten.jpg
https://commons.wikimedia.org/wiki/File:Chatterie_Sinh_%C3%A2g%C3%A9s_de_5_semaines.JPG
https://commons.wikimedia.org/wiki/File:Minotauro-42.jpg
https://commons.wikimedia.org/wiki/File:ANAKIN(1)_Aslan%27s_Bliss*PL.JPG
https://commons.wikimedia.org/wiki/File:Gatta_sull%27albero.jpg
https://commons.wikimedia.org/wiki/File:Sacr%C3%A9_de_birmanie2.JPG
https://commons.wikimedia.org/wiki/File:M%C3%A2le_couleur_cr%C3%A8me_%C3%A2g%C3%A9_de_3_ans.jpg
https://commons.wikimedia.org/wiki/File:Chocolat_tabby.jpg
https://commons.wikimedia.org/wiki/File:FLOYD_Aslan%27s_Bliss*PL.jpg
https://commons.wikimedia.org/wiki/File:FREYA_Aslan%27s_Bliss*PL.jpg
https://commons.wikimedia.org/wiki/File:Sacr%C3%A9_De_Birmanie.jpg
https://commons.wikimedia.org/wiki/File:Birman.jpg
https://commons.wikimedia.org/wiki/File:FENRIR_Aslan%27s_Bliss*PL.jpg
https://commons.wikimedia.org/wiki/File:Expo-minotauro.jpg
https://commons.wikimedia.org/wiki/File:Sinh_Fanny_couleur_lilas.JPG
https://commons.wikimedia.org/wiki/File:Violine_et_bb.jpg
https://commons.wikimedia.org/wiki/File:FREYR_Aslan%27s_Bliss*PL.jpg
https://commons.wikimedia.org/wiki/File:Heiliger_Birma_Kater_blue_point.jpg
https://commons.wikimedia.org/wiki/File:5_month_old_Chocolate_Point_Birman_kitten.jpg
https://commons.wikimedia.org/wiki/File:Blue-Point.jpg
https://commons.wikimedia.org/wiki/File:ANAKIN_Aslan%27s_Bliss*PL.JPG
https://commons.wikimedia.org/wiki/File:Heligbirma_kattunge.jpg
https://commons.wikimedia.org/wiki/File:Les_yeux_sont_plus_fonc%C3%A9_chez_les_chatons.jpg
https://commons.wikimedia.org/wiki/File:Birman_red_lynx_point_01.jpg
https://commons.wikimedia.org/wiki/File:Birma_blue_point_SBI_a_21.jpg
https://commons.wikimedia.org/wiki/File:Rbertin.jpg
https://commons.wikimedia.org/wiki/File:ELECTRA(2)_Aslan%27s_Bliss*PL.JPG
https://commons.wikimedia.org/wiki/File:Seal-tortie.jpg
https://commons.wikimedia.org/wiki/File:HP23-loto.jpg
https://commons.wikimedia.org/wiki/File:Sacr%C3%A9_de_Birmanie.jpg
https://commons.wikimedia.org/wiki/File:Minerva-24.jpg
https://commons.wikimedia.org/wiki/File:Diva_named_Sushi_..._(6036733604).jpg
https://commons.wikimedia.org/wiki/File:Jackomo.jpg
https://commons.wikimedia.org/wiki/File:FENRIR(1)_Aslan%27s_Bliss*PL.JPG
https://commons.wikimedia.org/wiki/File:Birman_red_lynx_point_02.jpg
https://commons.wikimedia.org/wiki/File:Blu-tortie-point-masch.jpg
https://commons.wikimedia.org/wiki/File:Heilige_Birma_seal-tabby-point_Cyrielles_Cheyenne.jpg
https://commons.wikimedia.org/wiki/File:SacreDeBirmanie.jpg
https://commons.wikimedia.org/wiki/File:Syl20Birmanseal.JPG
https://commons.wikimedia.org/wiki/File:Yeux_bleu_caract%C3%A9ristique_du_birman.jpg
https://commons.wikimedia.org/wiki/File:Bailey_cat.jpg
https://commons.wikimedia.org/wiki/File:Nicsha_Birman_15_(15521040851).jpg
https://commons.wikimedia.org/wiki/File:Yasmin_og_Morado_02_(3559052028)_(2009;_cropped_2024).jpg
https://commons.wikimedia.org/wiki/File:Harley-Belgrade.jpg
https://commons.wikimedia.org/wiki/File:P%C3%A9pita_Sacr%C3%A9_de_Birmanie.jpg
https://commons.wikimedia.org/wiki/File:Couleur_chocolat.jpg
https://commons.wikimedia.org/wiki/File:P%C3%A9pita_Blue_Eyes.jpg
https://commons.wikimedia.org/wiki/File:Blu-point.jpg
https://commons.wikimedia.org/wiki/File:ZB%C3%93J_Nin-Ti*PL_w_hodowli_Aslan%27s_Bliss*PL.JPG
https://commons.wikimedia.org/wiki/File:Chatte_birmane.jpg
https://commons.wikimedia.org/wiki/File:S*Birmastans_MARITZA_w_hodowli_Aslan%27s_Bliss*PL.JPG
https://commons.wikimedia.org/wiki/File:Byron.jpg
https://commons.wikimedia.org/wiki/File:Sinh_Valentine_couleur_bleu.jpg
https://commons.wikimedia.org/wiki/File:Chatterie_Sinh_couleur_chocolat-tabby.jpg
https://commons.wikimedia.org/wiki/File:Yasmin_og_Morado_08_(3559055034).jpg
https://commons.wikimedia.org/wiki/File:7-month-old_Birman_kitten_(2006).jpg
https://commons.wikimedia.org/wiki/File:Birma_SBI_n.jpg
https://commons.wikimedia.org/wiki/File:BEOWULF_Aslan%27s_Bliss*PL.JPG

British Shorthair:
https://commons.wikimedia.org/wiki/File:British_shortair.jpg
https://commons.wikimedia.org/wiki/File:Bkhchoc.jpg
https://commons.wikimedia.org/wiki/File:Britse_korthaar_Maylin.jpg
https://commons.wikimedia.org/wiki/File:BlackTortieBritishShorthair.jpg
https://commons.wikimedia.org/wiki/File:Britse_korthaar.jpg
https://commons.wikimedia.org/wiki/File:British_shorthair_Olivia2.jpg
https://commons.wikimedia.org/wiki/File:Chamiro.jpg
https://commons.wikimedia.org/wiki/File:Daliawi.JPG
https://commons.wikimedia.org/wiki/File:Catbalu_Cuddleton_british_shorthair.jpg
https://commons.wikimedia.org/wiki/File:Brittiskt_korthar.jpg
https://commons.wikimedia.org/wiki/File:Dymkabritancat.png
https://commons.wikimedia.org/wiki/File:British_Shorthair_tricolore_(cropped).jpg
https://commons.wikimedia.org/wiki/File:A_blue_and_white_hawksbill_British_shorthair_cat.jpg
https://commons.wikimedia.org/wiki/File:Sherri_with_mouse.jpg
https://commons.wikimedia.org/wiki/File:Britse_korthaar_Ginny.jpg
https://commons.wikimedia.org/wiki/File:Kitten_(5499148392).jpg
https://commons.wikimedia.org/wiki/File:Kitten_(5499148560)_(2011;_cropped_2023).jpg
https://commons.wikimedia.org/wiki/File:In_bath_room.jpg
https://commons.wikimedia.org/wiki/File:Kitten_(5499148600).jpg
https://commons.wikimedia.org/wiki/File:British_IMG_5421_(2744014765).jpg
https://commons.wikimedia.org/wiki/File:British_Short_Hair.jpeg
https://commons.wikimedia.org/wiki/File:BKH-Kater.jpg

Ragdoll:
https://commons.wikimedia.org/wiki/File:Pounce_(6237692467).jpg
https://commons.wikimedia.org/wiki/File:Ragdoll_(cat_breed).jpg
https://commons.wikimedia.org/wiki/File:Elonadolls.jpg
https://commons.wikimedia.org/wiki/File:Ragdoll_Cat---ZaiZai.jpg
https://commons.wikimedia.org/wiki/File:A_Real_Ragdoll_seal_colourpoint.jpg
https://commons.wikimedia.org/wiki/File:Ragdoll_from_Gatil_Ragbelas.jpg
https://commons.wikimedia.org/wiki/File:Ragdoll_Bianka.jpg
https://commons.wikimedia.org/wiki/File:Gato_Ragdoll_BreedingCat.jpg
https://commons.wikimedia.org/wiki/File:Gato_Ragdoll_Breedingcat.jpg
https://commons.wikimedia.org/wiki/File:Seal_Point_mitted_Ragdoll_BreedingCat.jpg
https://commons.wikimedia.org/wiki/File:Ragdoll_Katzen_von_Woodnewchurch_(5).JPG
https://commons.wikimedia.org/wiki/File:Yago_Expo_Feline-TICA.jpg
https://commons.wikimedia.org/wiki/File:R_-_AngelGirls_Quadruple_Grand_Champion_Echoglen_Pounce_DeLeon_(7640053066).jpg
https://commons.wikimedia.org/wiki/File:Ragdoll_Blue_Colourpoint.jpg

Persian:
https://commons.wikimedia.org/wiki/File:Coffee_Cat_(51085818632)_(2023;_cropped_2024).jpg
https://commons.wikimedia.org/wiki/File:Macska_szatyorban.JPG
https://commons.wikimedia.org/wiki/File:%E9%87%91%E5%90%89%E6%8B%89.jpg
https://commons.wikimedia.org/wiki/File:Persian_cat_chinchilla_golden_male_TORA_grooming_silver_female_HIME_social_grooming_or_allogrooming.jpg
https://commons.wikimedia.org/wiki/File:IMGc7190.jpg
https://commons.wikimedia.org/wiki/File:Autumn_Black_Cat_(50425149482)_(2020;_cropped_2023).jpg
https://commons.wikimedia.org/wiki/File:Kat-Expo_in_Ahoy_in_Rotterdam_een_van_de_deelnemende_katten,_Bestanddeelnr_929-4854_(cropped).jpg
https://commons.wikimedia.org/wiki/File:1F9A7679edsm.jpg
https://commons.wikimedia.org/wiki/File:I_hate_fish_to_pieces...%5E_-_Je_suis_incapable_de_sentir_le_poisson_-_panoramio.jpg
https://commons.wikimedia.org/wiki/File:Wonja.jpg
https://commons.wikimedia.org/wiki/File:A_white_persian_cat_(4985430014).jpg
https://commons.wikimedia.org/wiki/File:Maxx_july_2009_(4759459042).jpg
https://commons.wikimedia.org/wiki/File:GatitosPersas.jpg
https://commons.wikimedia.org/wiki/File:%E0%B8%9B%E0%B8%B2%E0%B8%8F%E0%B8%B4%E0%B8%AB%E0%B8%B2%E0%B8%A3%E0%B8%B4%E0%B8%A2%E0%B9%8C_%E0%B8%81%E0%B8%A3%E0%B8%B0%E0%B8%88%E0%B9%88%E0%B8%B2%E0%B8%87%E0%B8%A1%E0%B8%A5_(%E0%B9%80%E0%B8%9E%E0%B8%8A%E0%B8%A3)7.jpg
https://commons.wikimedia.org/wiki/File:Persian_Cat_01.jpg