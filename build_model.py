"""YOLO-World modelini classes.txt dagi sinflar bilan 'pishirib' custom.pt ga saqlaydi."""
import os
from ultralytics import YOLOWorld

name = os.getenv("MODEL", "yolov8s-worldv2.pt")
classes = []
for line in open("classes.txt", encoding="utf-8"):
    line = line.strip()
    if line and not line.startswith("#"):
        classes.append(line.split("|")[0].strip())

print(f"{name}: {len(classes)} ta sinf")
m = YOLOWorld(name)
m.set_classes(classes)
m.save("custom.pt")
print("custom.pt tayyor")
