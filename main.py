import io, time, threading
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from ultralytics import YOLOWorld

# classes.txt: "english|uzbek" — model faqat inglizcha nomni tushunadi
EN, UZ = [], []
for line in open("classes.txt", encoding="utf-8"):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = [p.strip() for p in line.split("|")]
    EN.append(parts[0])
    UZ.append(parts[1] if len(parts) > 1 and parts[1] else parts[0])

model = YOLOWorld("custom.pt")
lock = threading.Lock()
model.predict(Image.new("RGB", (640, 640)), imgsz=640, verbose=False)  # isitib qo'yish

app = FastAPI()


@app.get("/")
def index():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"ok": True, "classes": len(EN)}


@app.post("/detect")
def detect(file: UploadFile = File(...), conf: float = 0.25):
    try:
        img = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except Exception:
        return JSONResponse({"error": "Rasm o'qilmadi"}, status_code=400)
    conf = min(max(conf, 0.01), 0.95)
    t = time.time()
    with lock:
        r = model.predict(img, conf=conf, imgsz=640, max_det=100, verbose=False)[0]
    items = []
    for b in r.boxes:
        i = int(b.cls[0])
        items.append({
            "label": UZ[i] if i < len(UZ) else str(i),
            "en": EN[i] if i < len(EN) else str(i),
            "score": round(float(b.conf[0]), 3),
            "box": [round(v, 1) for v in b.xyxy[0].tolist()],
        })
    return {"w": img.width, "h": img.height, "ms": int((time.time() - t) * 1000), "items": items}
