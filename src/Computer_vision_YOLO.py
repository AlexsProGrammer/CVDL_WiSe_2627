from ultralytics import YOLO

model = YOLO("yolo11n.pt")

def detect_animals(arrayoftensors, device):
    resultslist = []
    for i in range(len(arrayoftensors)):
        results = model.predict(source=arrayoftensors[i], conf=0.5, iou=0.3, device=device, max_det=15, save=False)
        resultslist.append(results)
        # iou is the minimal intersection over union threshold for a detection to be considered valid. A higher value means stricter criteria for overlapping boxes.
        # conf = confidence 
        # device is if we want it to run on cpu or gpu
        # max_det is the maximum number of detections to return
    return resultslist

def crop_and_organize(resultslist):
    cropped_images = []
    for results in resultslist:
        indices = boxes.conf.argsort(descending=True)
        cropped_images.append(indices)
    for i in range(len(cropped_images)):
        for j in range(len(cropped_images[i])):
            
        
