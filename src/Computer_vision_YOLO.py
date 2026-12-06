from ultralytics import YOLO

model = YOLO("yolo11n.pt")

def detect_animals(arrayoftensors, device):
    resultslist = []
    for i in range(len(arrayoftensors)):
        results = model.predict(source=arrayoftensors[i].unsqueeze(0), conf=0.5, iou=0.3, device=device, max_det=15, save=False, classes= [15,16])
        resultslist.append(results[0])
        # iou is the minimal intersection over union threshold for a detection to be considered valid. A higher value means stricter criteria for overlapping boxes.
        # conf = confidence 
        # device is if we want it to run on cpu or gpu
        # max_det is the maximum number of detections to return
    return resultslist

def crop_and_organize(resultslist):
    cropped_images = []
    sorted_boxesall = []
    for results in resultslist:
        areas = results.boxes.xywh[:, 2] * results.boxes.xywh[:, 3]
        indices = areas.argsort(descending=True)
        sorted_boxes = results.boxes[indices]
        sorted_boxesall.append(sorted_boxes)
        #sorting the boxes 
    for i in range(len(sorted_boxesall)):
        animals = []
        for j in range(len(sorted_boxesall[i])):
            x1, y1, x2, y2 = sorted_boxesall[i][j].xyxy[0].int().tolist()
            animals.append([x1, y1, x2, y2])
        cropped_images.append(animals)
    return cropped_images
        
    