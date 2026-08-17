from pathlib import Path
from ultralytics import YOLO
import yaml
import torch


ROOT = Path(
    r"C:\Users\VERSHA KANSAL\.cache\kagglehub\datasets\banuprasadb\visdrone-dataset\versions\1\VisDrone_Dataset"
)

train_images = ROOT / "VisDrone2019-DET-train" / "images"
val_images = ROOT / "VisDrone2019-DET-val" / "images"

# YOLO needs a YAML file describing the dataset
data = {
    "train": str(train_images),
    "val": str(val_images),

    "names": {
        0: "pedestrian",
        1: "people",
        2: "bicycle",
        3: "car",
        4: "van",
        5: "truck",
        6: "tricycle",
        7: "awning-tricycle",
        8: "bus",
        9: "motor",
    }
}

with open("visdrone.yaml", "w") as f:
    yaml.dump(data, f)


# Load pretrained YOLO
model = YOLO("yolo11n.pt")


# Use GPU if available, otherwise CPU
device = 0 if torch.cuda.is_available() else "cpu"

print("Training on:", device)


# Train
model.train(
    data="visdrone.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    device=device
)

