# Run the training loop multiple times with different models or different parameters

import statistics
from pathlib import Path

from scripts.train import train


out_dir_folder = Path("runs")
default_dataset_dir = Path("data/output/dataset_v2")

use_det_box_fils = False
default_det_box_file = Path("boxes.csv")

enable_mlflow = True

experiment_name = "breed-classification"
default_epochs = 80
default_batch_size = 64
default_lr = 1e-3
# Every model is trained once per seed; models are compared by the median (see scripts/README.md -> Seeds).
# Everyone uses the same seeds so the comparison is fair. Can be overwritten per model with "seeds": [...]
default_seeds = [0, 1, 2]

# Edit Vars and the models you want to run
models_to_train = [
    {
        "model": "mlp",
        "run-name": "mlp_e80_b64_lr3_nd_v0"
        # "data-dir": dataset_dir,
        # "out-dir": "runs/test_run",
        # "lr": 1e-4,
        # "epochs": 25,
        # "batch-size": 64,
        # "det-box-file": boxes.csv
    },
    {
        "model": "lenet",
        "run-name": "lenet_e80_b64_lr3_nd_v0"
    },
    {
        "model": "alexnet",
        "run-name": "alexnet_e80_b64_lr3_nd_v0"
    },
    {
        "model": "resnet18",
        "run-name": "resnet18_e80_b64_lr3_nd_v0"
    },
    {
        "model": "resnet34",
        "run-name": "resnet34_e80_b64_lr3_nd_v0"
    },
    {
        "model": "preact_resnet18",
        "run-name": "preact_resnet18_e80_b64_lr3_nd_v0"
    },
    {
        "model": "preact_resnet34",
        "run-name": "preact_resnet34_e80_b64_lr3_nd_v0"
    },
    {
        "model": "efficientnet_b0",
        "run-name": "efficientnet_b0_e80_b64_lr3_nd_v0"
    },
    {
        "model": "convnext_atto",
        "run-name": "convnext_atto_e80_b64_lr3_nd_v0"
    },
    {
        "model": "convnext_tiny",
        "run-name": "convnext_tiny_e80_b48_lr3_nd_v0",
        "batch-size": 48
    },
]


def run_multi_train():
    for idx, item in enumerate(models_to_train):
        # Check if all fields are set that are required
        if not item.get("model") or (enable_mlflow and not item.get("run-name")):
            print(f"In item {idx} model key " + ("or run-name" if enable_mlflow else "") + "is missing")
            continue
        
        data_dir = item.get("data-dir") if item.get("data-dir") else default_dataset_dir
        out_dir = item.get("out-dir") if item.get("out-dir") else (out_dir_folder / item.get("run-name"))
    
        epochs = item.get("epochs") if item.get("epochs") else default_epochs
        batch_size = item.get("batch-size") if item.get("batch-size") else default_batch_size
        lr = item.get("lr") if item.get("lr") else default_lr
                
        det_box_file = None if not use_det_box_fils else (item.get("det-box-file") if item.get("det-box-file") else default_det_box_file)
        
        print(f"\n\nMulti Train Run {idx+1}/{len(models_to_train)}. Model: {item.get("model")} | Run-Name: {item.get("run-name")} | Epochs: {epochs} | Batch-Size: {batch_size} | Learning-Rate: {lr}\n")
        seeds = item.get("seeds") if item.get("seeds") else default_seeds

        results = []
        for seed in seeds:
            print(f"--- Seed {seed} ---")
            result = train(data_dir, item.get("model"), det_box_file, out_dir / f"seed_{seed}", epochs, batch_size, lr, enable_mlflow, experiment_name, f"{item.get('run-name')}_seed{seed}", seed)
            results.append(result)

        acc_scores = [r["best_val_acc"] for r in results]
        f1_scores = [r["best_val_f1"] for r in results]
        print(f"Model {item.get('model')}: Median Acc {statistics.median(acc_scores) * 100:.2f}% | Median Macro-F1 {statistics.median(f1_scores):.4f} ({len(seeds)} seeds)")






def main():
    run_multi_train()


if __name__ == "__main__":
    main()