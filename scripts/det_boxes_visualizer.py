
import argparse
from pathlib import Path




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset EDA & Label Auditor")

    parser.add_argument("--out-dir", type=Path, default=Path("eda_output"))
    parser.add_argument("--grid-size", type=int, default=4, help="Grid size eg 4x4")
    parser.add_argument("--det-box-file", type=Path, default=None, help="e.g. boxes.csv, same name in train/ and val/")
     
    

def run_visualizer(
    out_dir: Path,
    grid_size: int,
    det_box_file: Path,
) -> None:
    pass


def main() -> None:
    args = parse_args()
    run_visualizer(
        out_dir=args.out_dir,
        grid_size=args.grid_size,
        det_box_file=args.det_box_file,
    )


if __name__ == "__main__":
    main()