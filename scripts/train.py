# Unified Training & MLflow Runner
# Trains classification models (scratch CNN or pretrained backbones) in Normal (local) or MLflow mode

# Diagram:
#   1. Init - get Device & MLFlow is setup if available
#   2. Dataloader - Get Train & Val Loader
#   3. Init Model - Get the Model
#   4. Create Run in MLFlow - if MLFlow is active
#   5. Train Loop:
#   5.1. Train one Epoch - use Train Dataset 
#   5.2. Evaluate after one epoch - use Val Dataset
#   5.3. Append train_loss & val_loss
#   5.4. Send metrics also to mlflow
#   5.5. Save best model weights by comparing f1 scores
#   5.6. Save plots from loss & confusion matrix locally and in mlflow

import os
import argparse
import subprocess
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm
from dotenv import load_dotenv

try:
    import mlflow
except ImportError:
    mlflow = None

from inference import CLASSES

load_dotenv()  # Loads MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD from .env

NUM_CLASSES = len(CLASSES) + 1  # 20 target breeds (0..19) + 1 reject class (20)


# --- CLI Flags ---

# --data-dir (required): root dataset folder containing train/ and val/ subfolders
# --out-dir (optional): folder to save checkpoints, metrics, and plots locally
# --epochs (optional): number of training epochs
# --batch-size (optional): batch size
# --lr (optional): learning rate
# --mlflow (optional): enable MLflow tracking (falls back to normal mode with warning if unconfigured)
# --experiment-name (optional): MLflow experiment name
# --run-name (optional): MLflow run name

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Breed Classifier")

    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with train/ and val/ subfolders")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/exp1"), help="Where to save outputs")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)

    # MLflow flags
    parser.add_argument("--mlflow", action="store_true", help="Enable MLflow tracking")
    parser.add_argument("--experiment-name", type=str, default="breed-classification")
    parser.add_argument("--run-name", type=str, default="baseline_run")

    return parser.parse_args()


# --- Helpers ---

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


# --- Train & Eval Steps ---

def train_one_epoch(model, train_loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0

    for images, labels in tqdm(train_loader, desc="Train", leave=False): # leave=False removes the progress bar (optional)
        images = images.to(device) # 
        labels = labels.to(device)

        optimizer.zero_grad()
        pred = model(images)
        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0) # Multiply by size of batch to get the loss back to a total sum of the batch (eg Batch size 32, but last batch is only 6, these 6 images would have higher impact)

    return total_loss / len(train_loader.dataset) # Divide Loss by length of dataset to remove the scaling we just did above


def evaluate(model, val_loader, criterion, device) -> tuple[float, float, float, list, list]:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Val  ", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            pred = model(images)
            loss = criterion(pred, labels)
            total_loss += loss.item() * labels.size(0) # Same as in train_one_epoch

            predicted_classes = pred.argmax(dim=1)
            all_preds.extend(predicted_classes.cpu().tolist()) # Moves tensore from GPU back to RAM (cpu) and convert to normal list
            all_labels.extend(labels.cpu().tolist())

    val_loss = total_loss / len(val_loader.dataset)
    correct = sum(p == y for p, y in zip(all_preds, all_labels)) # Get the amount of correct predicted labels
    val_acc = correct / len(all_labels) # Convert to 0-1
    val_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return val_loss, val_acc, val_f1, all_preds, all_labels


def save_plots(train_losses, val_losses, y_true, y_pred, out_dir: Path):
    # 1. Loss curve
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(out_dir / "loss_curve.png", bbox_inches="tight")
    plt.close()

    # 2. Confusion matrix
    # visual grid (heatmap) comparing model predicted labels against the true labels
    labels_names = CLASSES + ["REJECT"]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_names)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    fig.savefig(out_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)


# --- Main Training Loop ---

def train(data_dir: Path, out_dir: Path, epochs: int, batch_size: int, lr: float, enable_mlflow: bool, experiment_name: str, run_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    use_mlflow = check_mlflow(enable_mlflow)

    # TODO: Load train_loader and val_loader
    # Note: Make sure label -1 in labels.csv is mapped to index 20 for CrossEntropyLoss!
    # Example: train_loader, val_loader = get_dataloaders(data_dir, batch_size)
    train_loader = None
    val_loader = None

    # TODO: Initialize model
    # Example: model = ScratchCNN()
    model = None

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()  # Applies softmax internally, so model outputs raw logits

    # Setup MLflow run if available, otherwise use an empty context
    if use_mlflow:
        mlflow.set_experiment(experiment_name)
        run_context = mlflow.start_run(run_name=run_name)
    else:
        run_context = nullcontext()

    with run_context:
        if use_mlflow:
            mlflow.log_params({
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "model": model.__class__.__name__,
            })
            mlflow.set_tags({
                "git_commit": get_git_commit(),
                "author": os.getenv("MLFLOW_TRACKING_USERNAME", "unknown"),
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            })

        best_val_f1 = 0.0
        train_losses = []
        val_losses = []

        for epoch in range(epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc, val_f1, all_preds, all_labels = evaluate(model, val_loader, criterion, device)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Acc: {val_acc * 100:.2f}% | Macro-F1: {val_f1:.4f}"
            )

            if use_mlflow:
                mlflow.log_metrics(
                    {"train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1},
                    step=epoch,
                )

            # Save best model weights
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model_path = out_dir / "best_model.pth"
                torch.save(model.state_dict(), best_model_path)
                if use_mlflow:
                    mlflow.log_artifact(str(best_model_path), artifact_path="checkpoints")

        # Save plots locally and optionally upload to MLflow
        save_plots(train_losses, val_losses, all_labels, all_preds, out_dir)
        if use_mlflow:
            mlflow.log_artifact(str(out_dir / "loss_curve.png"), artifact_path="plots")
            mlflow.log_artifact(str(out_dir / "confusion_matrix.png"), artifact_path="plots")


def main():
    args = parse_args()
    train(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        enable_mlflow=args.mlflow,
        experiment_name=args.experiment_name,
        run_name=args.run_name
    )


if __name__ == "__main__":
    main()