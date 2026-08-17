from pathlib import Path
from ultralytics import YOLO
import yaml
import torch
model = YOLO("best.pt")
