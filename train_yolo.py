from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

DATASET_DIR = Path("data/yolo_dataset").resolve()
YAML_PATH = DATASET_DIR / "data.yaml"

if not YAML_PATH.exists():
    raise FileNotFoundError(f"หาไฟล์ไม่เจอ: {YAML_PATH}")

with open(YAML_PATH, "r", encoding="utf-8") as f:
    data_cfg = yaml.safe_load(f)

data_cfg["path"] = str(DATASET_DIR)
data_cfg["train"] = "train/images"
data_cfg["val"] = "valid/images"
data_cfg.pop("test", None)

with open(YAML_PATH, "w", encoding="utf-8") as f:
    yaml.safe_dump(data_cfg, f, sort_keys=False)

if __name__ == "__main__":
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

    model = YOLO("yolov8s.pt")
    model.train(
        data=str(YAML_PATH),
        epochs=300,          # เทรนยาวให้กราฟวิ่งจนสุด
        patience=50,         # หยุดอัตโนมัติถ้า 50 รอบติดกันไม่ดีขึ้น
        imgsz=1280,          # ดันความละเอียดช่วยจับไอคอนจิ๋วช่วงต้นเกม
        batch=2,             # พอดี VRAM 6GB และเพิ่มความถี่อัปเดตน้ำหนัก
        hsv_h=0.15,          # สุ่มสลับเฉดสี ไม่ยึดติดเฉพาะทีมสีสว่าง
        hsv_s=0.7,
        hsv_v=0.45,          # สุ่มความสว่าง-มืด ช่วยจับทีมสีเข้มบนพื้นมืด
        scale=0.6,           # สุ่มซูมเข้า-ออก จำลองทั้งเต็มแมพและแมพซูม
        device=device,
        workers=0,
        cache=True,
        project="runs/detect",
        name="pubg_player_v2",
        exist_ok=True,
    )
