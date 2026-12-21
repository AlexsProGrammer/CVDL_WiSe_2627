from ultralytics import YOLO
import csv


def detect_animals_batched(arrayofimages, device, maxdet, model, batch_size=16):
    """Run YOLO detection in batches on a single model instance (fast & low VRAM on GPU)."""
    resultslist = []
    for i in range(0, len(arrayofimages), batch_size):
        batch = arrayofimages[i:i + batch_size]
        results = model.predict(
            source=batch,
            conf=0.5,
            iou=0.3,
            device=device,
            max_det=maxdet,
            save=False,
            classes=[15, 16],
            verbose=False,
        )
        resultslist.extend(results)
    return resultslist


def detect_animals(arrayofimages, device, maxdet, model=YOLO("yolo26x.pt")):
    resultslist = []
    for i in range(len(arrayofimages)):
        image = arrayofimages[i]
        results = detect_animal_on_img(image, device, maxdet, model)
        resultslist.append(results[0])
    return resultslist

def detect_animal_on_img(image, device, maxdet, model):
    results = model.predict(source=image, conf=0.5, iou=0.3, device=device, max_det=maxdet, save=False, classes=[15,16], verbose=False)
    return results
    # iou is the minimal intersection over union threshold for a detection to be considered valid. A higher value means stricter criteria for overlapping boxes.
    # conf = confidence 
    # device is if we want it to run on cpu or gpu
    # max_det is the maximum number of detections to return


def crop_and_organize(resultslist):
    sorted_boxesall = []
    for results in resultslist:
        sorted_boxes = crop_and_organize_on_img(results)
        sorted_boxesall.append(sorted_boxes)
        #sorting the boxes 
   
    return sorted_boxesall

def crop_and_organize_on_img(results):
    areas = results.boxes.xywh[:, 2] * results.boxes.xywh[:, 3]
    indices = areas.argsort(descending=True)
    return results.boxes[indices]


def save_boxes(sorted_boxesall, filenames, csv_path):
     with open(csv_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["filename", "x1", "y1", "x2", "y2"])
            for i in range(len(sorted_boxesall)):      
                if len(sorted_boxesall[i]) == 0:
                    writer.writerow([filenames[i], "", "", "", ""])
                    continue
                for j in range(len(sorted_boxesall[i])):
                    x1, y1, x2, y2 = sorted_boxesall[i][j].xyxy[0].int().tolist()
                    writer.writerow([filenames[i], x1, y1, x2, y2])

    
