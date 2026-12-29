# Compare "two separate models" (one cat model + one dog model) with the joint model (one model for all classes)
#
# Both systems are tested on exactly the same val images and scored with the official labels (-1, 0..19).
#
# How the two-model system answers one image:
#   1. look at what the detector saw (column "cls" in the boxes csv): cat, dog or nothing
#   2. cat     -> the cat model answers (only its 10 cat breeds or -1 are possible)
#      dog     -> the dog model answers (only its 10 dog breeds or -1 are possible)
#      nothing -> the answer is -1 directly, no model is asked
#
# Printed results (per seed and the median over the seeds):
#   joint               joint model, every image goes through the model (like the val score during training)
#   joint_nobox_reject  joint model, but images without a detector box are answered with -1 (same rule as above)
#   split               cat model + dog model, routed by the detector
#   split_true_species  cat model + dog model, but breed images are routed by their TRUE species
#                       (shows how much is lost only because the detector mixes up cat and dog)
#
# The fair comparison is "split" vs. "joint_nobox_reject": both use the same rule for images without a box.
#
# Usage:
#   python -m scripts.compare_species_split --data-dir data/output/dataset_v3 --det-box-file boxes.csv --model resnet18 \
#       --joint-run runs/<joint run> --cat-run runs/<cat run> --dog-run runs/<dog run> --seeds 0 1 2
#   The run folders are the --out-dir folders of scripts.train (they contain s_<seed>/best_model.pth).
#   All three runs have to use the same --model, the same --dataset-norm-type and the same seeds.

import argparse
import statistics
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts.train import MODELS, DATASET_NORMS
from src.dataset import AnimalDataset
from src.models import PRETRAINED_MODELS, REJECT_INDEX, SPECIES_LABELS, get_device
from src.models import to_official_labels, to_official_labels_for_species

REJECT = -1                                            # official label of the reject class
OFFICIAL_LABELS = [REJECT] + list(range(REJECT_INDEX)) # -1, 0, ..., 19 -> the macro-F1 is always taken over all of them
SYSTEMS = ["joint", "joint_nobox_reject", "split", "split_true_species"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two separate cat/dog models with the joint model")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset folder with the val/ subfolder")
    parser.add_argument("--det-box-file", type=Path, required=True, help="boxes csv in val/, needs the column cls (cat / dog)")
    parser.add_argument("--model", type=str, required=True, choices=list(MODELS.keys()), help="architecture of all three models")
    parser.add_argument("--joint-run", type=Path, required=True, help="--out-dir of the joint run (--species all)")
    parser.add_argument("--cat-run", type=Path, required=True, help="--out-dir of the cat run (--species cat)")
    parser.add_argument("--dog-run", type=Path, required=True, help="--out-dir of the dog run (--species dog)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="e.g. --seeds 0 1 2 (the same seeds as in training)")
    parser.add_argument("--dataset-norm-type", type=str, default="imagenet", choices=DATASET_NORMS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/compare_species_split"), help="Where comparison.csv is saved")
    return parser.parse_args()


def load_model(model_name: str, weights_path: Path, device: torch.device):
    # Builds the architecture and loads the weights that scripts.train saved (best_model.pth)
    if not weights_path.exists():
        raise SystemExit(f"[ERROR] weights not found: {weights_path}")
    if model_name in PRETRAINED_MODELS:
        model = MODELS[model_name](pretrained=False) # no download of ImageNet weights, our own weights are loaded next
    else:
        model = MODELS[model_name]()
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def predict_logits(model, loader, device: torch.device) -> torch.Tensor:
    # Runs all val images through the model, returns the raw outputs [number of images, 21] (same order as the dataset)
    all_logits = []
    with torch.no_grad():
        for images, _ in tqdm(loader, desc="Predict", leave=False):
            images = images.to(device)
            logits = model(images)
            all_logits.append(logits.cpu())
    return torch.cat(all_logits)


def true_species_of(label: int):
    # cat / dog for a breed label, None for a reject image (its label -1 does not tell us the species)
    for species, species_labels in SPECIES_LABELS.items():
        if label in species_labels:
            return species
    return None


def combine_predictions(joint_pred: list, cat_pred: list, dog_pred: list, detector_species: list, true_species: list) -> dict:
    # Builds the final answer of every system for every image.
    # joint_pred / cat_pred / dog_pred: answer of each model for every val image (official labels)
    # detector_species: "cat", "dog" or None (no box) for every val image
    # true_species: "cat", "dog" or None (reject image) for every val image
    predictions = {system: [] for system in SYSTEMS}

    for idx in range(len(joint_pred)):
        route = detector_species[idx]

        # joint model: always answers
        predictions["joint"].append(joint_pred[idx])

        # joint model with the pipeline rule: no box -> -1
        if route is None:
            predictions["joint_nobox_reject"].append(REJECT)
        else:
            predictions["joint_nobox_reject"].append(joint_pred[idx])

        # two separate models, routed by the detector
        if route == "cat":
            predictions["split"].append(cat_pred[idx])
        elif route == "dog":
            predictions["split"].append(dog_pred[idx])
        else:
            predictions["split"].append(REJECT)

        # two separate models, breed images routed by their true species (reject images keep the detector route)
        perfect_route = route
        if true_species[idx] is not None:
            perfect_route = true_species[idx]
        if perfect_route == "cat":
            predictions["split_true_species"].append(cat_pred[idx])
        elif perfect_route == "dog":
            predictions["split_true_species"].append(dog_pred[idx])
        else:
            predictions["split_true_species"].append(REJECT)

    return predictions


def score(true_labels: list, predictions: list) -> tuple[float, float]:
    # accuracy and macro-F1 over all 21 official labels
    acc = float(accuracy_score(true_labels, predictions))
    macro_f1 = float(f1_score(true_labels, predictions, labels=OFFICIAL_LABELS, average="macro", zero_division=0))
    return acc, macro_f1


def print_routing(true_species: list, detector_species: list) -> None:
    # How often does the detector send an image to the right model?
    print("\nRouting by the detector (val images):")
    for group in ["cat", "dog", None]:
        group_name = "reject images" if group is None else f"{group} breeds"
        n_total = 0
        n_cat = 0
        n_dog = 0
        n_no_box = 0
        for idx in range(len(true_species)):
            if true_species[idx] != group:
                continue
            n_total += 1
            if detector_species[idx] == "cat":
                n_cat += 1
            elif detector_species[idx] == "dog":
                n_dog += 1
            else:
                n_no_box += 1
        if n_total == 0:
            continue
        print(
            f"  {group_name:13s}: {n_total:5d} images | detector says cat {100 * n_cat / n_total:5.1f}% | "
            f"dog {100 * n_dog / n_total:5.1f}% | no box {100 * n_no_box / n_total:5.1f}%"
        )


def main():
    args = parse_args()
    device = get_device()
    print(f"Device: {device}")

    # 1. Val images: ALL of them (no species filter), never augmented, fixed order
    val_data = AnimalDataset(args.data_dir / "val", args.det_box_file, norm=args.dataset_norm_type)
    if "cls" not in val_data.labels_df.columns:
        raise SystemExit(
            f"[ERROR] {args.det_box_file} has no column 'cls' (cat / dog). "
            "Create the boxes csv again with the detector (scripts.train with --run-detector)."
        )
    val_loader = DataLoader(dataset=val_data, batch_size=args.batch_size, shuffle=False)

    true_labels = [int(label) for label in val_data.labels_df["label"]]
    true_species = [true_species_of(label) for label in true_labels]
    detector_species = []
    for value in val_data.labels_df["cls"]:
        if pd.isna(value):
            detector_species.append(None) # empty cell = the detector found no box
        else:
            detector_species.append(value)

    print_routing(true_species, detector_species)

    # 2. One comparison per seed: joint model of seed s vs. cat model + dog model of seed s
    rows = []
    for seed in args.seeds:
        print(f"\n===== seed {seed} =====")
        model_predictions = {}
        for name, run_dir in [("joint", args.joint_run), ("cat", args.cat_run), ("dog", args.dog_run)]:
            model = load_model(args.model, run_dir / f"s_{seed}" / "best_model.pth", device)
            logits = predict_logits(model, val_loader, device)
            if name == "joint":
                model_predictions[name] = to_official_labels(logits).tolist()
            else:
                model_predictions[name] = to_official_labels_for_species(logits, name).tolist()
            del model # free the memory before the next model is loaded

        predictions = combine_predictions(
            model_predictions["joint"],
            model_predictions["cat"],
            model_predictions["dog"],
            detector_species,
            true_species,
        )
        for system in SYSTEMS:
            acc, macro_f1 = score(true_labels, predictions[system])
            rows.append({"seed": seed, "system": system, "acc": acc, "macro_f1": macro_f1})
            print(f"  {system:19s} | Acc {acc * 100:6.2f}% | Macro-F1 {macro_f1:.4f}")

    # 3. Median over the seeds (same idea as in scripts.train: one lucky seed does not change the median much)
    print(f"\n===== Median over {len(args.seeds)} seed(s) =====")
    for system in SYSTEMS:
        acc_scores = [row["acc"] for row in rows if row["system"] == system]
        f1_scores = [row["macro_f1"] for row in rows if row["system"] == system]
        acc_median = statistics.median(acc_scores)
        f1_median = statistics.median(f1_scores)
        rows.append({"seed": "median", "system": system, "acc": acc_median, "macro_f1": f1_median})
        print(f"  {system:19s} | Acc {acc_median * 100:6.2f}% | Macro-F1 {f1_median:.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "comparison.csv"
    pd.DataFrame(rows).to_csv(out_file, index=False)
    print(f"\nSaved: {out_file.resolve()}")


if __name__ == "__main__":
    main()
