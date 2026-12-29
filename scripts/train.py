# Unified Training & MLflow Runner
# Trains classification models (scratch CNN or pretrained backbones) in Normal (local) or MLflow mode

# Diagram:
#   1. Init - get Device & MLFlow is setup if available
#   2. Dataloader - Get Train & Val Loader
#   3. Init Model - Get the Model (scratch or pretrained)
#   4. Create Run in MLFlow - if MLFlow is active
#   5. Train Loop:
#   5.1. Train one Epoch - use Train Dataset 
#   5.2. Evaluate after one epoch - use Val Dataset
#   5.3. Append train_loss & val_loss
#   5.4. Send metrics also to mlflow
#   5.5. Save best model weights by comparing f1 scores
#   5.6. Save plots from loss & confusion matrix locally and in mlflow
#   6. Repeat 1-5 for every seed in --seeds and save the median over all seeds in seed_summary.csv

# Usage:
#   python -m scripts.train --data-dir data/output/main --model resnet18 --epochs 80 --lr 1e-3 --batch-size 64 --seeds 0 1 2 --out-dir runs/resnet18
#   -> trains resnet18 3 times (seed 0, 1, 2), results in runs/resnet18/seed_<X>/ and runs/resnet18/seed_summary.csv
#   Compare models by the MEDIAN over the seeds, and everyone uses the same seeds (0 1 2).
#   More info: scripts/README.md -> "Seeds"

import os
import random
import argparse
import subprocess
import statistics
from pathlib import Path
from contextlib import nullcontext
import psutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm
from dotenv import load_dotenv
from ultralytics import YOLO

try:
    import mlflow
except ImportError:
    mlflow = None

from inference import CLASSES
from src.utils import load_imgs_from_path_in_array
from src.Computer_vision_YOLO import detect_animals_batched, crop_and_organize, save_boxes
from src.dataset import get_dataloaders
from src.models import NUM_CLASSES, SPECIES_LABELS, get_device, to_training_labels, unfreeze_all
from src.models import (PRETRAINED_MODELS, alexnet_pretrained, resnet18_pretrained, resnet34_pretrained, 
                        preact_resnet18_pretrained, preact_resnet34_pretrained, efficientnet_b0_pretrained, 
                        convnext_atto_pretrained, convnext_tiny_pretrained)
from src.models.scratch import (MLP, LeNet5, AlexNet, resnet18, resnet34, preact_resnet18, preact_resnet34,
                                efficientnet_b0, convnext_atto, convnext_tiny)

from src.Focalloss import FocalLoss

load_dotenv()  # Loads MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD from .env

PRETRAINED_WARMUP_EPOCHS = 5  # Frozen Head Warumup for Pretrained models

DETECTOR_BATCH_SIZE = 16 # Batch size for detector, increases majorly the perormance for detecting boxes, instead of running each images alone
CONF_DETECTOR = 0.15 # Confidence für Detector

process = psutil.Process(os.getpid()) # Get Process PID
process.cpu_percent(interval=None) # Init CPU baseline before training starts

# NUM_CLASSES (21 = 20 breeds + 1 reject class) and get_device() come from src/models/common.py,
# so every file uses the same values.

# All models that can be chosen with --model
SCRATCH_MODELS = {
    "mlp": MLP,
    "lenet": LeNet5,
    "alexnet": AlexNet,
    "resnet18": resnet18,
    "resnet34": resnet34,
    "preact_resnet18": preact_resnet18,
    "preact_resnet34": preact_resnet34,
    "efficientnet_b0": efficientnet_b0,
    "convnext_atto": convnext_atto,
    "convnext_tiny": convnext_tiny,
}

MODELS = {**SCRATCH_MODELS, **PRETRAINED_MODELS}

#all optimizers that can be chosen with --optimizer
OPTIMIZERS = ["adam", "adamw", "sgd"]

#Normalisation settings to be chosen with --dataset-norm-type
DATASET_NORMS = ["simple", "imagenet"]

#Which images are used, to be chosen with --species: all = joint model (baseline), cat / dog = model for one species only
SPECIES_CHOICES = ["all"] + list(SPECIES_LABELS.keys())

DETECTOR_MODELS = ["none", "yolo11n", "yolo26x"]


# --- CLI Flags ---

# --data-dir (required): root dataset folder containing train/ and val/ subfolders
# --model (required): which model to train, one of the names in MODELS
# --optimizer (optional): adam (default, baseline), adamw, sgd
# --out-dir (optional): folder to save checkpoints, metrics, and plots locally
# --run-detector (optional): Run the detector, disable this is want to reuse a boxes.csv, but set the --detector flag cause this only logs which detector models was used for the boxes.csv
# --detector (optional): set the model for detector, creates det-box-file in train and val subfolder (REQUIRES: --det-box-file file name)
# --det-box-file (optional): csv filename for detector boxes inside train/ and val/ (no flag = whole images)
# --dataset-norm-type (optional): set the type how images are normalized (imagenet is needed for pretrained models)
# --augment (optional): random data augmentation for the train images (flip, small rotation, brightness/contrast),
#                       val images are never changed; not set = no augmentation (baseline)
# --species (optional): all (default) = one joint model for all 21 classes; cat / dog = train a model only on the images
#                       of this species ("two separate models" experiment, needs a boxes csv with the column cls)
# --epochs (optional): number of training epochs
# --batch-size (optional): batch size
# --lr (optional): learning rate
# --weight-decay (optional): pulls weights towards 0 in every step, good against overfitting
# --cosine-warmup (optional): number of warmup epochs for the cosine scheduler (e.g. 3); not set = fixed lr as before
# --label-smoothing (optional): softens the target labels (e.g. =0.1 leads to ~90% for the correct class instead of 100%),
#                               so the model gets less overconfident -> good against overfitting
# --Focalloss (optional): enable Focal Loss -> adjusts the loss to focus more on hard examples (e.g. rare classes) and less on easy examples (e.g. common classes)s
# --patience (optional): early stopping, stops if the val macro-F1 did not improve for this many epochs (e.g. 5); not set = no early stopping (like first scratch)
# --min-delta (optional): minimum increase of the val macro-F1 that counts as an improvement (default 0.0 = every increase counts)
# --seeds (optional): one or more seeds, e.g. --seeds 0 1 2 -> the model is trained once per seed
# --mlflow (optional): enable MLflow tracking (falls back to normal mode with warning if unconfigured)
# --experiment-name (optional): MLflow experiment name
# --run-name (optional): MLflow run name

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Breed Classifier")
    parser.add_argument("--loss", choices=["focal", "cross_entropy"], default="cross_entropy", help="Loss function (label smoothing requires cross_entropy)")

    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with train/ and val/ subfolders")
    parser.add_argument("--model", type=str, required=True, choices=list(MODELS.keys()))
    parser.add_argument("--optimizer", type=str, default="adam", required=False, choices=OPTIMIZERS,
                        help="adam (default, baseline), adamw, sgd (with momentum 0.9, needs a higher --lr, ca. 0.01-0.1)")
    
    parser.add_argument("--out-dir", type=Path, default=Path("runs/exp1"), help="Where to save outputs")
    
    parser.add_argument("--run-detector", action="store_true", help="Enable the detector to run the images here in train.py. Deactivate it if you want to use a already created boxes.csv.")
    parser.add_argument("--detector", type=str, default="none", choices=DETECTOR_MODELS, help="Enable Detector, creates det-box-file csv")
    parser.add_argument("--det-box-file", type=Path, default=None, help="e.g. boxes.csv, same name in train/ and val/")
    
    parser.add_argument("--dataset-norm-type", type=str, default="imagenet", choices=DATASET_NORMS)
    #data augmentation: only the train images are changed at random, the val images always stay the same
    parser.add_argument("--augment", action="store_true",
                        help="random data augmentation for the train split (flip, small rotation, brightness/contrast); not set = no augmentation (baseline)")
    #two separate models experiment: train only on the images for one species (see AnimalDataset in src/dataset.py)
    parser.add_argument("--species", type=str, default="all", choices=SPECIES_CHOICES,
                        help="all = one joint model for all classes (baseline); cat / dog = model only for this species (needs a boxes csv with the column cls)")
    
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    #if adamw is called with weight-decay=0 (default), it works like adam
    parser.add_argument("--weight-decay", type=float, default=0.0, 
                        help="0 = no weight decay (baseline). Typical: adamw 0.01-0.05, sgd 1e-4 to 5e-4. Ignored for adam.")
    parser.add_argument("--cosine-warmup", type=int, default=None,
                        help="cosine scheduler with this many warmup epochs (e.g. 3, 0 = no warmup); not set = fixed lr as before")
    #label smoothing: the target is no longer 100% for the correct class and 0% for all others, but a little bit spread evenly over classes 
    #(depending on smoothing value)
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="0 = no label smoothing (hard labels, baseline). Typical: 0.1, useful range ca. 0.05-0.2")
    #early stopping: stops the training when the val macro-F1 does not get better anymore
    parser.add_argument("--patience", type=int, default=None,
                        help="stop after this many epochs without val F1 improvement (e.g. 5-10); not set = train all epochs")
    parser.add_argument("--min-delta", type=float, default=0.0,
                        help="minimum val F1 increase that counts as improvement (e.g. 0.001); 0 = every increase counts")
    
    # Default is one seed (0): same behaviour as before, but now reproducible.
    # For a fair model comparison use several seeds and compare the median.
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="e.g. --seeds 0 1 2")

    # MLflow flags
    parser.add_argument("--mlflow", action="store_true", help="Enable MLflow tracking")
    parser.add_argument("--experiment-name", type=str, default="breed-classification")
    parser.add_argument("--run-name", type=str, default="baseline_run")
    parser.add_argument("--Focalloss", action="store_true", help="Enable Focal Loss")

    return parser.parse_args()


# --- Helpers ---

def set_seed(seed: int):
    # Every random thing in training gets the same seed:
    # weight initialisation, dropout, shuffling (python, numpy and torch random number generators).
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # CPU (and MPS)
    torch.cuda.manual_seed_all(seed) # all NVIDIA GPUs (does nothing without CUDA)

    # cuDNN picks the fastest algorithm by default, which can change results a little bit.
    # These two lines make it always use the same algorithm (a bit slower, but reproducible).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def check_mlflow(use_mlflow: bool) -> bool:
    # Checks if --mlflow is set and properly configured in .venv and .env.
    if not use_mlflow:
        return False
    if mlflow is None:
        print("[WARNING] --mlflow is set, but 'mlflow' is not installed in .venv. Running locally instead.")
        return False
    if not os.getenv("MLFLOW_TRACKING_URI"):
        print("[WARNING] --mlflow is set, but MLFLOW_TRACKING_URI is missing in .env. Running locally instead.")
        return False
    return True


def get_process_metrics(device: torch.device) -> dict:
    # CPU % and RAM (in MB)
    metrics = {
        "proc/cpu_percent": process.cpu_percent(interval=None) / psutil.cpu_count(),
        "proc/ram_mb": process.memory_info().rss / (1024 ** 2),
    }

    # VRAM (only when running on CUDA)
    if device.type == "cuda":
        metrics["proc/gpu_mem_allocated_mb"] = torch.cuda.memory_allocated(device) / (1024 ** 2)
        metrics["proc/gpu_mem_peak_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        torch.cuda.reset_peak_memory_stats(device) # Reset peak per epoch

    # Apple GPU MPS
    elif device.type == "mps":
        metrics["proc/gpu_mem_allocated_mb"] = torch.mps.current_allocated_memory() / (1024 ** 2)
        metrics["proc/gpu_mem_driver_mb"] = torch.mps.driver_allocated_memory() / (1024 ** 2)

    return metrics

def get_optimizer(name: str, parameters, lr: float, weight_decay: float):
    """Create the optimizer for training.

    Args:
        name (str): 'adam', 'adamw' or 'sgd'
        parameters: model parameters to optimize (model.parameters())
        lr (float): learning rate
        weight_decay (float): pulls the weights towards 0 in every step (regularisation
            against overfitting); only used for adamw and sgd. Typical values:
            adamw ca. 0.01-0.05, sgd ca. 1e-4 to 5e-4

    Returns:
        torch.optim.Optimizer: the optimizer
            - adam:  as before (baseline), no weight decay
            - adamw: Adam with decoupled weight decay
            - sgd:   SGD with momentum 0.9 (needs a higher lr than adam, ca. 0.01-0.1)
    """
    if name == "adam":
        return torch.optim.Adam(params=parameters, lr=lr) #Adam has no weight decay, like in the scratch model
    elif name == "adamw":
        return torch.optim.AdamW(params=parameters, lr=lr, weight_decay=weight_decay)
    elif name == "sgd":
        return torch.optim.SGD(params=parameters, lr=lr, momentum=0.9, weight_decay=weight_decay)

def get_scheduler(optimizer, total_epochs: int, cosine_warmup: int | None, eta_min: float = 1e-5):
    """Create the learning rate scheduler for training (scratch or pretrained).

    Args:
        optimizer (torch.optim.Optimizer): optimizer whose learning rate will be updated once per epoch
        total_epochs (int): number of epochs this scheduler runs over
            (for pretrained models: remaining epochs after frozen head warmup)
        cosine_warmup (int | None): controls the scheduler mode:
            - None: no scheduler (learning rate stays fixed)
            - 0: cosine decay only over total_epochs
            - > 0: linear warmup for this many epochs, then cosine decay
        eta_min (float): target minimum learning rate at the end of cosine decay
            (automatically capped at 10% of the optimizer's starting lr)

    Returns:
        torch.optim.lr_scheduler.LRScheduler | None: the scheduler, or None if cosine_warmup is None
            - warmup: LinearLR raises lr from 10% to 100% of base_lr over cosine_warmup epochs
            - cosine: CosineAnnealingLR lowers lr smoothly from base_lr down to safe_eta_min
    """
    if cosine_warmup is None:
        return None
    t_max = max(1, total_epochs - cosine_warmup)
    # Make sure eta_min is never higher than the starting lr
    base_lr = optimizer.param_groups[0]["lr"]
    safe_eta_min = min(eta_min, base_lr * 0.1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=safe_eta_min)
    if cosine_warmup == 0:
        return cosine
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=cosine_warmup)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[cosine_warmup])


# --- Train & Eval Steps ---

def train_one_epoch(model, train_loader, optimizer, criterion, device: torch.device) -> float:
    model.train()
    total_loss = 0.0

    for images, labels in tqdm(train_loader, desc="Train", leave=False): # leave=False removes the progress bar (optional)
        labels = to_training_labels(labels) # official label -1 -> index 20, CrossEntropyLoss needs labels >= 0
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        pred = model(images)
        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0) # Multiply by size of batch to get the loss back to a total sum of the batch (eg Batch size 32, but last batch is only 6, these 6 images would have higher impact)

    return total_loss / len(train_loader.dataset) # Divide Loss by length of dataset to remove the scaling we just did above


def evaluate(model, val_loader, criterion, device: torch.device) -> tuple[float, float, float, float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Val  ", leave=False):
            labels = to_training_labels(labels)  # official label -1 -> index 20
            images = images.to(device)
            labels = labels.to(device)

            pred = model(images)
            loss = criterion(pred, labels)
            total_loss += loss.item() * labels.size(0)  # undo batch averaging

            predicted_classes = pred.argmax(dim=1)
            all_preds.extend(predicted_classes.cpu().tolist())  # GPU tensor -> CPU Python list[int]
            all_labels.extend(labels.cpu().tolist())

    val_loss = total_loss / len(val_loader.dataset)
    correct = sum(p == y for p, y in zip(all_preds, all_labels))
    val_acc = correct / len(all_labels) if all_labels else 0.0
    val_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    val_recall = float(recall_score(all_labels, all_preds, average="macro", zero_division=0))
    val_precision = float(precision_score(all_labels, all_preds, average="macro", zero_division=0))

    return val_loss, val_acc, val_f1, val_recall, val_precision, all_preds, all_labels


def save_plots(train_losses: list, val_losses: list, y_true, y_pred, out_dir: Path):
    # 1. Loss curve
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(out_dir / "loss_curve.png", bbox_inches="tight")
    plt.close()

    labels_names = CLASSES + ["REJECT"]
    label_ids = list(range(NUM_CLASSES))

    # 2. Confusion matrix
    # visual grid (heatmap) comparing model predicted labels against the true labels
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_names)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    fig.savefig(out_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)
    
    # safe confusion matrix normalized from 0-1
    # 1. Raw counts version
    cm_norm = confusion_matrix(y_true, y_pred, labels=label_ids, normalize="true")
    fig, ax = plt.subplots(figsize=(10, 8))
    disp_norm = ConfusionMatrixDisplay(
        confusion_matrix=cm_norm, display_labels=labels_names
    )
    disp_norm.plot(ax=ax, xticks_rotation=45, colorbar=False, values_format=".2f", text_kw={"fontsize": 6})
    fig.savefig(out_dir / "confusion_matrix_normalized.png", bbox_inches="tight")
    plt.close(fig)


# --- Main Training Loop ---

def run_detector(data_dir: Path, det_box_file: Path, device: torch.device, detector: str) -> None:
    # Runs the YOLO detector on train/ and val/ and saves the boxes as csv (det_box_file) in each subfolder.
    # Called only ONCE in main() (not once per seed), because the boxes are the same for every seed.
    detector_model = YOLO(f"{detector}.pt")
    print("Running all images through detector. Please wait ...")
    for subdir in ["train", "val"]:
        imgs_arr, filenames = load_imgs_from_path_in_array(data_dir / subdir)
        detected_boxes_list = detect_animals_batched(imgs_arr, device, maxdet=1, model=detector_model, batch_size=DETECTOR_BATCH_SIZE, conf=CONF_DETECTOR)
        sorted_boxes = crop_and_organize(detected_boxes_list)
        save_boxes(sorted_boxes, filenames, data_dir / subdir / det_box_file)
    print(f"Done, created {det_box_file}.")


def train(
        data_dir: Path, 
        model_name: str, 
        det_box_file, 
        out_dir: Path, 
        epochs: int, 
        batch_size: int, 
        lr: float, 
        enable_mlflow: bool, 
        experiment_name: str, 
        run_name: str, 
        seed: int,
        detector: str,
        dataset_norm_type: str = "imagenet",
        optimizer_name: str = "adam",
        weight_decay: float = 0.0, 
        cosine_warmup: int=None,
        label_smoothing: float = 0.0,
        patience: int = None,
        min_delta: float = 0.0,
        loss_name: str = "focal",
        augment: bool = False,
        species: str = "all"
    ) -> dict:
    # Trains one model with one seed. Returns the scores of the best epoch (best val F1).
    set_seed(seed) # has to be called BEFORE the model is created, so the weight init uses the seed

    device = get_device() # cuda (NVIDIA) -> mps (Mac) -> cpu
    print(f"Device: {device} | Seed: {seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    use_mlflow = check_mlflow(enable_mlflow)
    
    # --species all -> None = no filter (all images); cat / dog -> only the images for this species
    species_filter = None if species == "all" else species
    train_loader, val_loader = get_dataloaders(data_dir, batch_size, det_box_file, seed=seed, norm=dataset_norm_type, augment=augment, species=species_filter)
    print(f"Species: {species} | Train images: {len(train_loader.dataset)} | Val images: {len(val_loader.dataset)}")

    model = MODELS[model_name]()
    is_pretrained_model = model_name in PRETRAINED_MODELS

    model = model.to(device) 

    # Update the schedular (dynamic lr) depending if its a pretrained or scratch model
    if is_pretrained_model:
        # train only the unfrozen head at --lr; keep LR fixed (no cosine scheduler yet)
        head_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = get_optimizer(optimizer_name, head_params, lr=lr, weight_decay=weight_decay)
        scheduler = None
    else:
        optimizer = get_optimizer(optimizer_name, model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = get_scheduler(optimizer, epochs, cosine_warmup)

    # Loss
    if loss_name == "focal":
        if label_smoothing != 0.0:
            raise ValueError("Label smoothing requires --loss cross_entropy.")
        alpha = torch.ones(NUM_CLASSES)
        alpha[20] = 0.5
        criterion = FocalLoss(gamma=2.0, alpha=alpha).to(device)
        loss_params = {"loss": loss_name, "gamma": criterion.gamma, "alpha_reject": alpha[20].item()}
    elif loss_name == "cross_entropy":
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing).to(device)
        loss_params = {"loss": loss_name}
    else:
        raise ValueError(f"Unknown loss: {loss_name}")

    # Setup MLflow run if available, otherwise use an empty context
    run_id = None
    if use_mlflow:
        mlflow.set_experiment(experiment_name)
        # mlflow.set_system_metrics_sampling_interval(5) # Default is 10sec
        run_context = mlflow.start_run(run_name=run_name, log_system_metrics=True)
        run_id = run_context.info.run_id
    else:
        run_context = nullcontext()

    with run_context:
        if enable_mlflow:
            print(f"MLFlow run_id: {run_id}")
        if use_mlflow:
            mlflow.log_params({
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "model": model_name,
                "det_box_file": det_box_file or "none (whole images)",
                "seed": seed,
                "dataset": data_dir.name,
                "dataset_norm_type": dataset_norm_type,
                "augment": augment,
                "species": species,
                "detector": detector,
                "detector_conf": CONF_DETECTOR,
                "cpu_count": psutil.cpu_count(),
                **loss_params,
                "weight_decay": weight_decay,
                "optimizer": optimizer_name,
                "cosine_warmup": cosine_warmup if cosine_warmup is not None else "none (no scheduler)",
                "label_smoothing": label_smoothing,
                "patience": patience if patience is not None else "none (no early stopping)",
                "min_delta": min_delta
            })
            mlflow.set_tags({
                "git_commit": get_git_commit(),
                "author": os.getenv("MLFLOW_TRACKING_USERNAME", "unknown"),
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else device.type,
            })

        best_model_path = None
        best_val_f1 = 0.0
        best_val_acc = 0.0  # accuracy of the epoch with the best F1
        best_epoch = 0
        epochs_without_improvement = 0 #for early stopping
        train_losses = []
        val_losses = []
        best_labels = []
        best_preds = []

        for epoch in range(epochs):
            # Unfreeze layers of pretrained models after warmup
            if epoch == PRETRAINED_WARMUP_EPOCHS and is_pretrained_model:
                finetune_lr = lr * 0.1
                print(f"Unfreezing backbone at epoch {epoch + 1} (lr={finetune_lr:.1e})...")
                unfreeze_all(model)
                optimizer = get_optimizer(optimizer_name, model.parameters(), lr=finetune_lr, weight_decay=weight_decay)
                scheduler = get_scheduler(optimizer, epochs - PRETRAINED_WARMUP_EPOCHS, cosine_warmup)
        
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc, val_f1, val_recall, val_precision, all_preds, all_labels = evaluate(model, val_loader, criterion, device)
            
            current_lr = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step()   #update the lr once per epoch if scheduler is active

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Acc: {val_acc * 100:.2f}% | Macro-F1: {val_f1:.4f} | "
                f"Macro-Revall: {val_recall} | Macro-Precision: {val_precision}"
            )

            if use_mlflow:
                mlflow_metrics = {"train/train_loss": train_loss, "train/val_loss": val_loss, "train/val_acc": val_acc, 
                     "train/val_f1": val_f1, "train/val_recall": val_recall, "train/val_precision": val_precision,
                     "train/lr": current_lr}
                mlflow.log_metrics(mlflow_metrics, step=epoch)
                mlflow.log_metrics(get_process_metrics(device), step=epoch)

            
            # Save the best model weights, if there was (significant = min_delta) improvement
            if val_f1 > best_val_f1 + min_delta: 
                best_val_f1 = val_f1
                best_val_acc = val_acc
                best_labels = all_labels
                best_preds = all_preds
                best_epoch = epoch + 1
                best_model_path = out_dir / "best_model.pth"
                torch.save(model.state_dict(), best_model_path)
                if use_mlflow: 
                    mlflow.log_metrics(
                        {"train/best_val_f1": best_val_f1, "train/best_val_acc": best_val_acc},
                        step=epoch,
                    )
                epochs_without_improvement = 0 #reset counter for early stopping, if improvement was there
            else: 
                epochs_without_improvement += 1 #if new f1 is not better -> start counting for early stopping

            if patience is not None: #patience/Early Stopping optional
                if epochs_without_improvement >= patience: 
                    print(f'Early Stop after {epoch + 1} epochs due to no improvement for {epochs_without_improvement} epochs.')
                    break #MY PATIENCE RUNS OUT! :D

        # Save plots locally and optionally upload to MLflow
        plot_labels = best_labels if best_labels else all_labels
        plot_preds = best_preds if best_preds else all_preds
        save_plots(train_losses, val_losses, plot_labels, plot_preds, out_dir)
        if use_mlflow:
            print("\nUploading Data to MLFlow Server. Please wait ...")
            mlflow.log_artifact(str(out_dir / "loss_curve.png"), artifact_path="plots")
            mlflow.log_artifact(str(out_dir / "confusion_matrix.png"), artifact_path="plots")
            mlflow.log_artifact(str(out_dir / "confusion_matrix_normalized.png"), artifact_path="plots")
            # Save best model weights (only after epochs finished to not slow down training)
            if best_model_path:
                mlflow.log_artifact(str(best_model_path), artifact_path="checkpoints")
                mlflow.log_params({"best_val_f1": f"{best_val_f1:.2f}", "best_val_acc_percent": f"{best_val_acc * 100:.2f}"})

    return {"run-id": run_id, "seed": seed, "best_epoch": best_epoch, "best_val_f1": best_val_f1, "best_val_acc": best_val_acc}


def main():
    args = parse_args()
    enable_detector = True if args.detector != DETECTOR_MODELS[0] and args.run_detector else False
    
    # Detector (runs once, before all seeds)
    if enable_detector and not args.det_box_file:
        print("[Warning] run_detector set but no det_box_file name set. Please set a filename. Continuing without detector.")
        enable_detector = False

    if enable_detector:
        run_detector(args.data_dir, args.det_box_file, get_device(), args.detector)

    results = []

    # Train the same model once per seed. Every seed gets its own folder and MLflow run.
    for seed in args.seeds:
        print(f"\n===== {args.model} | seed {seed} =====")
        result = train(
            data_dir=args.data_dir,
            model_name=args.model,
            det_box_file=args.det_box_file,
            out_dir=args.out_dir / f"s_{seed}",
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            enable_mlflow=args.mlflow,
            experiment_name=args.experiment_name,
            run_name=f"{args.run_name}_s{seed}",
            seed=seed,
            dataset_norm_type=args.dataset_norm_type,
            detector=args.detector,
            optimizer_name=args.optimizer,
            weight_decay=args.weight_decay,
            cosine_warmup=args.cosine_warmup,
            label_smoothing=args.label_smoothing,
            patience=args.patience,
            min_delta=args.min_delta,
            loss_name=args.loss,
            augment=args.augment,
            species=args.species
        )
        results.append(result)

    # Summary over all seeds: the median is used to compare models
    # (one lucky or unlucky seed does not change the median much)
    f1_scores = [r["best_val_f1"] for r in results]
    acc_scores = [r["best_val_acc"] for r in results]

    print(f"\n===== Summary {args.model} ({len(results)} seeds) =====")
    acc_median = statistics.median(acc_scores)
    f1_median = statistics.median(f1_scores)
    acc_range_points = max(acc_scores) - min(acc_scores)
    for r in results:
        print(f"Seed {r['seed']}: best epoch {r['best_epoch']} | Acc {r['best_val_acc'] * 100:.2f}% | Macro-F1 {r['best_val_f1']:.4f}")
        # Safe medians also in run on mlflow
        if check_mlflow(args.mlflow) and len(results) > 1 and r["run-id"]:
            client = mlflow.tracking.MlflowClient()
            client.log_param(r['run-id'], "Summary_Seeds_acc_median", f"{acc_median:.2f}")
            client.log_param(r['run-id'], "Summary_Seeds_f1_median", f"{f1_median:.2f}")
            client.log_param(r['run-id'], "Summary_Seeds_acc_range_percent_points", f"{acc_range_points * 100:.2f}")
        
    print(f"Median Acc: {acc_median * 100:.2f}% | Median Macro-F1: {f1_median:.4f}")
    if len(results) > 1:
        # spread between the seeds: if two models differ less than this, the difference is probably just noise
        print(f"Range Acc: {acc_range_points * 100:.2f} percentage points")

    summary_df = pd.DataFrame(results)
    summary_df.to_csv(args.out_dir / "seed_summary.csv", index=False)
    print(f"Saved: {args.out_dir / 'seed_summary.csv'}")


if __name__ == "__main__":
    main()
