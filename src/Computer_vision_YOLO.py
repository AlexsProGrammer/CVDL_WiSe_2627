from ultralytics import YOLO
import csv
from torch import Tensor

model = YOLO("yolo11n.pt")

def detect_animals(arrayofimages, device):
    resultslist = []
    for i in range(len(arrayofimages)):
        image = arrayofimages[i]
        if isinstance(image, Tensor) and image.ndim == 3:
            image = image.unsqueeze(0)
        results = model.predict(source=image, conf=0.5, iou=0.3, device=device, max_det=15, save=False, classes= [15,16])
        resultslist.append(results[0])
        # iou is the minimal intersection over union threshold for a detection to be considered valid. A higher value means stricter criteria for overlapping boxes.
        # conf = confidence 
        # device is if we want it to run on cpu or gpu
        # max_det is the maximum number of detections to return
    return resultslist

def crop_and_organize(resultslist, filenames, csv_path="test_boxes.csv"):
    sorted_boxesall = []
    for results in resultslist:
        areas = results.boxes.xywh[:, 2] * results.boxes.xywh[:, 3]
        indices = areas.argsort(descending=True)
        sorted_boxes = results.boxes[indices]
        sorted_boxesall.append(sorted_boxes)
        #sorting the boxes 
    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "x1", "y1", "x2", "y2"])
        for i in range(len(sorted_boxesall)):      
            if len(sorted_boxesall[i]) == 0:
                writer.writerow([filenames[i], "", "", "", ""])
            for j in range(len(sorted_boxesall[i])):
                x1, y1, x2, y2 = sorted_boxesall[i][j].xyxy[0].int().tolist()
                writer.writerow([filenames[i], x1, y1, x2, y2])




    