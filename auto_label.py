from pathlib import Path
import shutil
from ultralytics import YOLO

SRC_DIR = Path("data/frames/for_yolo")
EXISTING_DIR = Path("data/yolo_dataset")
OUT_DIR = Path("data/auto_label_batch")
MODEL_PATH = Path("models/best.pt")

# 1. เช็กชื่อรูปเดิมที่เคยเข้า Dataset แล้ว (กันรูปซ้ำ)
used_prefixes = set()
for split in ["train", "valid"]:
    img_dir = EXISTING_DIR / split / "images"
    if img_dir.exists():
        for p in img_dir.glob("*"):
            used_prefixes.add(p.name.split(".rf.")[0])

# 2. คัดรูปใหม่: เน้นช่วงต้น-กลางเกม 8 รูป + ท้ายเกม 2 รูป
all_imgs = sorted(SRC_DIR.glob("*.jpg"))
candidates = [
    p for p in all_imgs
    if p.name.replace(".", "_") not in used_prefixes and p.stem not in used_prefixes
]

def pick_evenly(pool, k):
    if len(pool) <= k:
        return pool
    step = len(pool) / k
    return [pool[int(i * step)] for i in range(k)]

mid = len(candidates) // 2
selected = pick_evenly(candidates[:mid], 8) + pick_evenly(candidates[mid:], 2)
print(f"คัดรูปใหม่ได้ {len(selected)} รูป: {[p.name for p in selected]}")

# 3. สร้างโฟลเดอร์ output + data.yaml เพื่อให้ Roboflow รู้ว่า class 0 = player
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "data.yaml").write_text("names:\n  - player\n", encoding="utf-8")

# 4. ให้โมเดล v1 ตีกรอบอัตโนมัติ (ลด conf เหลือ 0.20 เพื่อให้เก็บตัวสีเข้มติดมาเยอะขึ้น)
model = YOLO(str(MODEL_PATH))

for img_path in selected:
    shutil.copy2(img_path, OUT_DIR / img_path.name)
    results = model.predict(
        source=str(img_path),
        imgsz=1088,
        conf=0.20,
        iou=0.50,
        verbose=False,
    )
    lines = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        x, y, w, h = box.xywhn[0].tolist()
        lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

    (OUT_DIR / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

print(f"เสร็จแล้ว! นำทั้งโฟลเดอร์ '{OUT_DIR}' ไปอัปโหลดใน Roboflow ได้เลย")
