from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR = BASE_DIR / "data" / "raw_videos"
FRAMES_DIR = BASE_DIR / "data" / "frames"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
ASSETS_DIR = BASE_DIR / "assets"

# พิกัด ROI (Region of Interest) สำหรับคลิปความละเอียด 1920x1080 (Full HD)
# รูปแบบ: (y1, y2, x1, x2) -> (ขอบบน, ขอบล่าง, ขอบซ้าย, ขอบขวา)

# 1. กรอบ Minimap มุมขวาล่างของจอ PUBG
MINIMAP_ROI = (785, 1055, 1625, 1895)

# 2. กรอบตัวเลขจำนวนคนเหลือ (ALIVE) มุมขวาบน
ALIVE_ROI = (25, 65, 1810, 1885)

# 3. กรอบ Kill Feed มุมขวาบน (ใต้เลข Alive ลงมา)
KILLFEED_ROI = (85, 280, 1450, 1895)

# ตั้งค่าความถี่ในการดึงภาพ (ดึงทุกๆ กี่วินาที)
SAMPLE_INTERVAL_SEC = 1.0