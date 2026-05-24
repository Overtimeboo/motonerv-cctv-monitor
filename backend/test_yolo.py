from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source="uploads/cctv_city_footage_opt.mp4",
    save=True,
    conf=0.35,
    classes=[0],  # person only
    device=0
)

print("Done")