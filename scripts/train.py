# Unified Training & MLflow Runner
# Trains classification models (scratch CNN or pretrained backbones) in Normal (local) or MLflow mode

# Pipeline Diagram:
#   [data_dir/train + data_dir/val] -> DataLoaders -> Model (21 classes: 0..19 breeds + 20=REJECT) # TODO is Reject 20 or everything +1?
#       -> Train/Val Loop -> Save best_model.pt + metrics + confusion_matrix.png (+ optional MLflow sync)


import os
import json
import random
import argparse
import subprocess
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm

# Optional .env support (safe if python-dotenv is not installed yet)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Single source of truth for classes (0..19) and REJECT (-1)
from inference import CLASSES, REJECT


# ---

# 20 target breeds (0..19) + 1 reject class (mapped to index 20 during PyTorch training)
REJECT_TRAIN_IDX = len(CLASSES) # 20
NUM_TOTAL_CLASSES = len(CLASSES) + 1

DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 1e-3               # learning_rate
DEFAULT_WEIGHT_DECAY = 1e-4     # adds a small penalty proportional to the size of the weights, shrink large weights slightly on every optimizer step so the weights dont get to big
DEFAULT_IMG_SIZE = 224
SEED = 37
NUM_WORKERS = 4


# --- CLI Flags ---

# --data-dir (required): root dataset folder containing train/ and val/ subfolders
# --out-dir (optional): folder to save checkpoints, metrics, and plots locally
# --arch (optional): model architecture name (e.g., scratch_cnn, resnet50, convnext_tiny)
# --epochs (optional): number of training epochs
# --batch-size (optional): mini-batch size
# --lr (optional): learning rate
# --weight-decay (optional): optimizer weight decay
# --optimizer (optional): adamw | adam | sgd
# --img-size (optional): input image resolution (HxW)
# --pretrained (optional): use pretrained weights (only allowed for non-baseline models!)
# --mlflow (optional): enable MLflow tracking (falls back to normal mode with warning if unconfigured)
# --experiment-name (optional): MLflow experiment name
# --run-name (optional): MLflow run name
# --seed (optional): random seed for reproducibility
# --workers (optional): DataLoader worker processes

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified PyTorch Model Trainer")

    # Required arguments
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Root dataset directory containing train/ and val/ folders",
    )

    # Output & experiment arguments
    parser.add_argument("--out-dir", type=Path, default=Path("runs/exp_01"), help="Local output folder")
    parser.add_argument(
        "--arch",
        type=str,
        default="scratch_cnn",
        choices=["scratch_cnn", "resnet50", "alexnet"],
        help="Model architecture to train",
    )
    parser.add_argument("--pretrained", action="store_true", help="Load pretrained backbone weights")

    # Hyperparameters
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adam", "sgd"])
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)

    # Mode flags (Normal local mode vs. MLflow VPS mode)
    parser.add_argument("--mlflow", action="store_true", help="Log metrics and artifacts to MLflow")
    parser.add_argument("--experiment-name", type=str, default="cvdl-animal-recognition")
    parser.add_argument("--run-name", type=str, default=None, help="Optional custom MLflow run name")

    # System arguments
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)

    args = parser.parse_args()

    if not args.data_dir.exists():
        parser.error(f"Dataset directory not found: {args.data_dir}")
    if args.arch == "scratch_cnn" and args.pretrained:
        parser.error("--pretrained cannot be used with 'scratch_cnn' (must be trained from random weights).")

    return args


# ---

# --- Helpers ---

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def setup_mlflow(use_mlflow: bool, experiment_name: str):
    """Validates .venv installation and .env configuration for MLflow.
    Returns the imported mlflow module if active, or None to fall back to normal mode.
    """
    if not use_mlflow:
        print("[INFO] Running in NORMAL (local) mode. Pass --mlflow to enable VPS experiment tracking.")
        return None

    # 1. Check if mlflow is installed in the active .venv
    if importlib.util.find_spec("mlflow") is None:
        print(
            "[WARNING] --mlflow flag is set, but 'mlflow' is NOT installed in your active .venv! "
            "Run 'pip install mlflow python-dotenv' or activate the right venv. Falling back to NORMAL mode."
        )
        return None

    # 2. Check if .env / MLFLOW_TRACKING_URI is configured
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri:
        print(
            "[WARNING] --mlflow flag is set, but MLFLOW_TRACKING_URI is missing or empty! "
            "Copy .env.example to .env and configure your VPS credentials. Falling back to NORMAL mode."
        )
        return None

    # 3. Attempt connection to the tracking server
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        print(f"[INFO] MLflow active -> Tracking URI: {tracking_uri} | Experiment: '{experiment_name}'")
        return mlflow
    except Exception as e:
        print(
            f"[WARNING] --mlflow flag is set, but could not connect to MLflow server ({e}). "
            "Falling back to NORMAL mode."
        )
        return None


# ---

# --- Modular Factories (Data, Model, Optimizer) ---

def build_dataloaders(
    data_dir: Path, img_size: int, batch_size: int, workers: int
) -> tuple[DataLoader, DataLoader]:
    """Creates train and validation DataLoaders from data_dir/train and data_dir/val."""
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    # TODO (Teammate - src/dataset.py): Replace this placeholder with your PetBreedDataset & transform factory!
    raise NotImplementedError(
        f"TODO: Connect src/dataset.py to load '{train_dir}' and '{val_dir}' (img_size={img_size})."
    )


def build_model(arch: str, num_classes: int = NUM_TOTAL_CLASSES, pretrained: bool = False) -> nn.Module:
    """Model registry allowing quick switching via --arch CLI flag."""
    if arch == "scratch_cnn":
        # TODO (Teammate - src/models/scratch_cnn.py): Import and return your custom from-scratch CNN
        raise NotImplementedError("TODO: Connect ScratchCNN")

    if arch in {"resnet50", "convnext_tiny", "efficientnet_b0"}:
        # TODO (Phase 2 - src/models/backbone.py): Import and return pretrained transfer-learning model
        raise NotImplementedError(f"TODO: Connect '{arch}' wrapper")

    raise ValueError(f"Unsupported architecture: {arch}")


def build_optimizer(model: nn.Module, opt_name: str, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


# ---

# --- Training, Evaluation & Plotting ---

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / max(total_samples, 1)


@torch.no_grad() # Disable Gradient calc, is same as with torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, list[int], list[int]]:
    model.eval()
    running_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, labels in tqdm(loader, desc="Val  ", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        preds = logits.argmax(dim=-1)
        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    avg_loss = running_loss / max(total_samples, 1)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return avg_loss, float(acc), float(macro_f1), y_true, y_pred


# visual grid (heatmap) comparing model predicted labels against the true labels
def save_confusion_matrix(y_true: list[int], y_pred: list[int], out_path: Path) -> None:
    display_labels = CLASSES + ["REJECT(-1)"]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_TOTAL_CLASSES)))

    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False, values_format="d")
    ax.set_title("Validation Confusion Matrix")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---

# --- Main ---

def run_trainer(
    data_dir: Path,
    out_dir: Path = Path("runs/exp_01"),
    arch: str = "scratch_cnn",
    pretrained: bool = False,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    optimizer_name: str = "adamw",
    img_size: int = DEFAULT_IMG_SIZE,
    use_mlflow: bool = False,
    experiment_name: str = "cvdl-animal-recognition",
    run_name: str | None = None,
    seed: int = SEED,
    workers: int = NUM_WORKERS,
) -> None:
    set_seed(seed)
    device = get_device()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check MLflow readiness (warns and returns None if --mlflow is set but unconfigured)
    mlflow_client = setup_mlflow(use_mlflow=use_mlflow, experiment_name=experiment_name)
    effective_run_name = run_name or f"{arch}_ep{epochs}_lr{lr}"

    config = {
        "data_dir": str(data_dir),
        "arch": arch,
        "pretrained": pretrained,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "optimizer": optimizer_name,
        "img_size": img_size,
        "seed": seed,
        "device": str(device),
        "git_commit": get_git_commit(),
    }

    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"\n{'='*65}")
    print(f"TRAINING RUN | Arch: {arch} | Device: {device} | Mode: {'MLFLOW' if mlflow_client else 'NORMAL'}")
    print(f"{'='*65}")

    # 1. Build DataLoaders, Model, Loss, Optimizer & Scheduler
    train_loader, val_loader = build_dataloaders(data_dir, img_size, batch_size, workers)
    model = build_model(arch=arch, num_classes=NUM_TOTAL_CLASSES, pretrained=pretrained).to(device)

    # TODO (Optional Phase 2): Pass class weights into CrossEntropyLoss if tuning -1 loss weight
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, optimizer_name, lr, weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Start MLflow context if active
    mlflow_run = None
    if mlflow_client is not None:
        mlflow_run = mlflow_client.start_run(run_name=effective_run_name)
        mlflow_client.log_params(config)
        mlflow_client.set_tags({
            "git_commit": config["git_commit"],
            "author": os.getenv("MLFLOW_TRACKING_USERNAME", "unknown"),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device),
        })

    best_val_f1 = -1.0
    best_ckpt_path = out_dir / "best_model.pt"
    history: list[dict] = []

    try:
        for epoch in range(1, epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc, val_f1, y_true, y_pred = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc*100:5.2f}% | Val Macro-F1: {val_f1:.4f} | LR: {current_lr:.2e}"
            )

            epoch_metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "lr": current_lr,
            }
            history.append(epoch_metrics)

            if mlflow_client is not None:
                mlflow_client.log_metrics(
                    {k: v for k, v in epoch_metrics.items() if k != "epoch"},
                    step=epoch,
                )

            # Save best checkpoint based on Macro-F1
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                torch.save(
                    {
                        "epoch": epoch,
                        "arch": arch,
                        "num_classes": NUM_TOTAL_CLASSES,
                        "val_macro_f1": val_f1,
                        "model_state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
                print(f"  --> Saved new best model (Macro-F1: {best_val_f1:.4f}) -> {best_ckpt_path}")

                if mlflow_client is not None:
                    mlflow_client.log_artifact(str(best_ckpt_path), artifact_path="checkpoints")

        # Save local history & final confusion matrix
        with open(out_dir / "metrics_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        # Reload best checkpoint to generate clean final confusion matrix
        best_state = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(best_state["model_state_dict"])
        _, _, _, best_y_true, best_y_pred = evaluate(model, val_loader, criterion, device)

        cm_path = out_dir / "confusion_matrix.png"
        save_confusion_matrix(best_y_true, best_y_pred, cm_path)
        print(f"\nTraining complete. Best Val Macro-F1: {best_val_f1:.4f} | Saved outputs to {out_dir}")

        if mlflow_client is not None:
            mlflow_client.log_metric("best_val_macro_f1", best_val_f1)
            mlflow_client.log_artifact(str(cm_path), artifact_path="plots")
            mlflow_client.log_artifact(str(out_dir / "metrics_history.json"), artifact_path="metrics")

    finally:
        if mlflow_run is not None:
            mlflow_client.end_run()


def main() -> None:
    args = parse_args()
    run_trainer(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        arch=args.arch,
        pretrained=args.pretrained,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer_name=args.optimizer,
        img_size=args.img_size,
        use_mlflow=args.mlflow,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        seed=args.seed,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()