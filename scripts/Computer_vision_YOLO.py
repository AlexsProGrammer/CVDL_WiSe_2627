from ultralytics import YOLO

model = YOLO("yolo11n.pt")

def detect_animals(arrayoftensors, device):
    for i in range(len(arrayoftensors)):
        results = model.predict(source=arrayoftensors[i], conf=0.5, iou=0.7, device=device, max_det=15, save=False)
        # iou is the minimal intersection over union threshold for a detection to be considered valid. A higher value means stricter criteria for overlapping boxes.
        # conf = confidence 
        # device is if we want it to run on cpu or gpu
        # max_det is the maximum number of detections to return
        
