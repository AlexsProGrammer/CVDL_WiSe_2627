import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from Computer_vision_YOLO import crop_and_organize, detect_animals


def check_csv(csv_path):
    source_dir = Path(__file__).resolve().parent
    photos = [
        source_dir / "a-dog-and-cat-sitting-next-to-each-other-on-a-yellow-background-free-photo.webp",
        source_dir / "chelsea.png",
    ]
    images = []
    for photo in photos:
        with Image.open(photo) as image:
            images.append(image.convert("RGB"))

    results = detect_animals(images, device="cpu")
    assert len(results) == len(photos)
    crop_and_organize(results, [photo.name for photo in photos], csv_path)

    expected_rows = []
    for photo, image, result, expected_classes in zip(photos, images, results, [{15, 16}, {15}]):
        assert set(result.boxes.cls.int().tolist()) == expected_classes, photo.name
        width, height = image.size
        detections = []
        for box in result.boxes:
            raw_x1, raw_y1, raw_x2, raw_y2 = box.xyxy[0].tolist()
            area = (raw_x2 - raw_x1) * (raw_y2 - raw_y1)
            coords = tuple(map(int, (raw_x1, raw_y1, raw_x2, raw_y2)))
            x1, y1, x2, y2 = coords
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, (photo.name, coords)
            detections.append((area, coords, result.names[int(box.cls.item())]))

        for _, coords, label in sorted(detections, key=lambda detection: -detection[0]):
            expected_rows.append([photo.name, *map(str, coords)])
            x1, y1, x2, y2 = coords
            print(f"{photo.name} ({width}x{height}): {label} {coords}, {(x2-x1)*(y2-y1)} px²")

    with csv_path.open(newline="") as file:
        header, *rows = csv.reader(file)
    assert header == ["filename", "x1", "y1", "x2", "y2"]
    assert rows == expected_rows, (rows, expected_rows)
    print("PASS: CSV header, filenames, box coordinates and descending area order")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLO on the two local test photos.")
    parser.add_argument("--csv", type=Path, help="Optional path for the generated CSV.")
    args = parser.parse_args()
    if args.csv is None:
        with TemporaryDirectory() as directory:
            check_csv(Path(directory) / "test_boxes.csv")
    else:
        check_csv(args.csv)
