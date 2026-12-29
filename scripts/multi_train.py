# Run the training loop multiple times with different models or different parameters

from pathlib import Path
import argparse
import subprocess
import sys

from src.models import get_device
from scripts.train import run_detector

# Resolve paths reliably regardless of where you run multi_train.py from
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
JOB_SCRIPT = SCRIPT_DIR / "train_job.sh"


out_dir_folder = Path("runs")
default_dataset_dir = Path("data/dataset_v3")

enable_detector = False # Toggle detector on of, eg for slurm. Run boxes on local device and include file in dataset, dont run detector again
default_detector_model = "yolo26x" # none, yolo11n, yolo26x
use_det_box_file = True
default_det_box_file = Path("boxes.csv")
version = "5" # 0 = Scratch | 5 = Pretrained Weights

enable_mlflow = True
experiment_name = f"breed-classification-d{default_detector_model}-{default_dataset_dir.name}-v{version}"

default_epochs = 80
default_batch_size = 32
default_lr = 1e-3
run_name_lr_str = "3"

default_loss = "cross_entropy" # cross_entropy, focal

# Data augmentation for the train images (see the AUG_ constants in src/dataset.py).
# False = baseline without augmentation. Can be overwritten per model with "augment": True / False
default_augment = False

# Which images a model is trained on: "all" = one joint model for all 21 classes (baseline),
# "cat" / "dog" = model only for this species ("two separate models" experiment, needs the column cls in the boxes csv).
# Can be overwritten per model with "species": "cat" / "dog"
default_species = "all"

# Every model is trained once per seed; models are compared by the median (see scripts/README.md -> Seeds).
# Everyone uses the same seeds so the comparison is fair. Can be overwritten per model with "seeds": [...]
default_seeds = [0, 1, 2]

# Edit Vars and the models you want to run
models_to_train = [
    # SCRATCH
    # {
    #     "model": "mlp",
    #     # "run-name": f"mlp_e80_b64_lr3__v0"
    #     # "data-dir": dataset_dir,
    #     # "out-dir": "runs/test_run",
    #     # "lr": 1e-4,
    #     # "epochs": 25,
    #     # "batch-size": 64,
    #     # "detector": "none"      # Never set detector here, only enable it globaly above with enable_detector
    #     # "det-box-file": boxes.csv
    #     # "loss": cross_entropy
    #     # "augment": True        # data augmentation on for this model (run name gets "_aug" at the end)
    #     # "species": "cat"       # train only on the cat images (run name gets "_cat" at the end), same for "dog"
    #     # "seeds": [0, 1, 2]
    #     # "time": "04:00:00"      # Custom sbatch run time, default is 4 hours set in the train_job.sh
    # },
    # {
    #     "model": "lenet",
    # },
    # {
    #     "model": "alexnet",
    # },
    # {
    #     "model": "resnet18",
    # },
    # {
    #     "model": "resnet34",
    #     "time": "07:00:00",
    # },
    # {
    #     "model": "preact_resnet18",
    # },
    # {
    #     "model": "preact_resnet34",
    #     "time": "07:00:00",
    # },
    # {
    #     "model": "efficientnet_b0",
    #     "time": "07:00:00",
    # },
    # {
    #     "model": "convnext_atto",
    #     "time": "07:00:00",
    # },
    # {
    #     "model": "convnext_tiny",
    #     "time": "27:00:00",
    # },
    
    # PRETRAINED
    {
        "model": "pre_alexnet",
    },
    {
        "model": "pre_resnet18",
    },
    {
        "model": "pre_resnet34",
        "time": "07:00:00",
    },
    {
        "model": "pre_preact_resnet18",
        "dataset-norm-type": "simple",
    },
    {
        "model": "pre_preact_resnet34",
        "dataset-norm-type": "simple",
        "time": "07:00:00",
    },
    {
        "model": "pre_efficientnet_b0",
        "time": "07:00:00",
    },
    {
        "model": "pre_convnext_atto",
        "time": "07:00:00",
    },
    {
        "model": "pre_convnext_tiny",
        "time": "27:00:00",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi Train")

    parser.add_argument("--run-slurm", action="store_true", help="Run as slurm scirpt for LMU CIP")
    
    return parser.parse_args()


# --- Helpers ---

def create_run_name(model_name: str, augment: bool = False, species: str = "all") -> str:
    run_name = f"{model_name}_e{default_epochs}_b{default_batch_size}_lr{run_name_lr_str}_d{default_detector_model}_v{version}"
    if augment:
        run_name += "_aug" # runs with and without augmentation need different names and output folders
    if species != "all":
        run_name += f"_{species}" # the cat model and the dog model need different names and output folders
    return run_name


def build_cli_args(run: dict) -> list[str]:
    cli_args = []
    if enable_mlflow:
        cli_args.append("--mlflow")

     # Build ["--model", "resnet50", "--lr", "0.001", ...] dynamically
    for key, val in run.items():
        # 1. Skip None values so "None" never gets passed as a string
        if val is None:
                    continue

        flag = f"--{key}"

        # 2. Handle boolean store_true flags cleanly
        if isinstance(val, bool):
            if val:
                cli_args.append(flag)
        # 3. Handle list flags like --seeds 0 1 2
        elif isinstance(val, (list, tuple)):
            cli_args.append(flag)
            cli_args.extend(str(v) for v in val)
        # 4. Standard string/number flags
        else:
            cli_args.extend([flag, str(val)])

    return cli_args

def create_slurm_job(run: dict) -> str:
    run["seeds"] = run.get("seeds", [])
    print(f"Run in Slurm Mode. Seeds {run.get('seeds', [])} are all run after each other")
    slurm_time = run.pop("time", None)
    
    # 1. Build ["--model", "resnet50", "--lr", "0.001", ...] dynamically
    cli_args = build_cli_args(run)

    # 2. Build command cleanly without empty strings ""
    cmd = ["sbatch"]
    if slurm_time:
        cmd.append(f"--time={slurm_time}")
    cmd.extend(["--parsable", str(JOB_SCRIPT)])
    cmd.extend(cli_args)

    # 3. Run with cwd=PROJECT_ROOT so $SLURM_SUBMIT_DIR and runs/logs always point to root/
    res = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()  # --parsable returns ONLY the clean numeric ID (e.g., "123456")

def create_local_run(run: dict) -> None:
    run["seeds"] = run.get("seeds", [])
    print(f"Run in Local Mode. Seeds {run['seeds']} are all run after each other")
    _ = run.pop("time", None) # Remove time from run, otherwise its added as args, which gives error in train.py scirpt
    
    # sys.executable ensures it uses your active .venv Python!
    # Use ["-m", "src.train"] cause train.py is run as a module
    cmd = [sys.executable, "-m", "scripts.train"] 
    cmd.extend(build_cli_args(run))

    # Note: Do NOT pass capture_output=True here so live tqdm/epoch logs print to your terminal
    subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        check=True,
    )


def create_detector_csv(data_dir: Path, det_box_file: Path, enable_detector: bool, default_detector_model: str) -> None:
    # If detector is set create boxes.csv
    if enable_detector and not det_box_file:
        print("[Warning] enable_detector set but no det_box_file name set. Please set a filename. Continuing without detector.")
        return False

    if enable_detector:
        run_detector(data_dir, det_box_file, get_device(), default_detector_model)


# --- Main Func ---
def run_multi_train(run_slurm: bool = False) -> None:
    if run_slurm and len(models_to_train) > 10:
        print("[ERROR]: Cant run more than 10 ")
        return
    job_ids = []

    (PROJECT_ROOT / "runs" / "logs").mkdir(parents=True, exist_ok=True)
    
    # Create detector csv once at the start
    create_detector_csv(default_dataset_dir, default_det_box_file, enable_detector, default_detector_model)
    
    for idx, item in enumerate(models_to_train):
        run = {}
        # Check if all fields are set that are required
        if not item.get("model"):
            print(f"In item {idx} model key is missing")
            continue
        run["model"] = item.get("model")
        # data augmentation on/off: per model ("augment" in the item) or the default from the top
        augment = item.get("augment", default_augment)
        # which images are used: per model ("species" in the item) or the default from the top
        species = item.get("species", default_species)
        run["run-name"] = item.get("run-name") if item.get("run-name") else create_run_name(item.get("model"), augment, species)
        run["experiment-name"] = experiment_name
        run["detector"] = default_detector_model
        run["time"] = item.get("time") if item.get("time") else None
        
        run["data-dir"]  = item.get("data-dir") if item.get("data-dir") else default_dataset_dir
        run["out-dir"] = item.get("out-dir") if item.get("out-dir") else (out_dir_folder / run.get("run-name"))
    
        run["epochs"] = item.get("epochs") if item.get("epochs") else default_epochs
        run["batch-size"] = item.get("batch-size") if item.get("batch-size") else default_batch_size
        run["lr"] = item.get("lr") if item.get("lr") else default_lr
        
        run["loss"] = item.get("loss") if item.get("loss") else default_loss
        run["augment"] = augment # True -> build_cli_args adds the flag --augment, False -> nothing is added
        if species != "all":
            run["species"] = species # adds --species cat / --species dog; "all" is already the default of train.py
                
        run["det-box-file"] = None if not use_det_box_file else (item.get("det-box-file") if item.get("det-box-file") else default_det_box_file)
        
        print(f"\n\nMulti Train Run {idx+1}/{len(models_to_train)}. Model: {item.get('model')} | Run-Name: {run.get('run-name')} | Epochs: {run.get('epochs')} | Batch-Size: {run.get('batch-size')} | Learning-Rate: {run.get('lr')}\n")
        run["seeds"] = item.get("seeds") if item.get("seeds") else default_seeds
        
        for opt_key in (
            "dataset-norm-type", "optimizer", "weight-decay",
            "cosine-warmup", "label-smoothing", "patience", "min-delta",
        ):
            if opt_key in item:
                run[opt_key] = item[opt_key]
        
        # If the data-dir is custom set run detector again with enable_detector is set
        if item.get("data-dir") and enable_detector:
            create_detector_csv(run.get("data-dir") , run.get("det-box-file"), enable_detector, default_detector_model)

        # Run with Slurm on LMU CIP
        if run_slurm:            
            job_id = create_slurm_job(run)
            job_ids.append(job_id)
            print(f"Queued {run.get('run-name')} -> Slurm Job ID: {job_id}")
        else: # OR Run Localy
            create_local_run(run)

    if run_slurm:
        print("All submitted Job IDs:", job_ids)





def main():
    args = parse_args()
    
    run_multi_train(run_slurm=args.run_slurm)


if __name__ == "__main__":
    main()
