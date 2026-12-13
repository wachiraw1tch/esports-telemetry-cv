import cv2
from src.config import (
    RAW_VIDEO_DIR, FRAMES_DIR,
    MINIMAP_ROI, TEAMS_ROI, ALIVE_ROI, PHASE_ROI, TIME_ROI
)

VIDEO_PATH = RAW_VIDEO_DIR / "pgc_match.mp4"
YOLO_DIR = FRAMES_DIR / "for_yolo"
YOLO_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    raise FileNotFoundError(f"หาไฟล์ไม่เจอ: {VIDEO_PATH}")

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration_sec = total_frames / fps

print(f"ความละเอียดคลิป: {w}x{h} | FPS: {fps:.2f} | ยาว: {duration_sec/60:.1f} นาที")

# 1. วาดกรอบเขียวเช็ก ROI ที่นาทีที่ 15 (เผื่อได้เห็นทั้งเลข ALIVE และแมพชัดๆ)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(15 * 60 * fps))
ret, frame = cap.read()
if ret:
    # บังคับรีไซส์เป็น 1920x1080 เผื่อตอนอัดความละเอียดไม่ใช่ Full HD เป๊ะ
    frame_1080 = cv2.resize(frame, (1920, 1080))
    debug = frame_1080.copy()
    for name, (y1, y2, x1, x2) in [
        ("MAP", MINIMAP_ROI),
        ("TEAMS", TEAMS_ROI),
        ("ALIVE", ALIVE_ROI),
        ("PHASE", PHASE_ROI),
        ("TIME", TIME_ROI),
    ]:
        cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(debug, name, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    debug_path = FRAMES_DIR / "debug_roi_pgc.jpg"
    cv2.imwrite(str(debug_path), debug)
    print(f"บันทึกภาพเช็กกรอบไว้ที่: {debug_path}")

# 2. หั่นภาพแมพออกมา 80 รูป กระจายเท่าๆ กันทั้ง 26 นาที เพื่อเอาไปเทรน YOLOv8
num_samples = 80
step = max(1, total_frames // num_samples)
saved = 0

for i in range(0, total_frames, step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ret, frame = cap.read()
    if not ret:
        break
    frame_1080 = cv2.resize(frame, (1920, 1080))
    y1, y2, x1, x2 = MINIMAP_ROI
    map_crop = frame_1080[y1:y2, x1:x2]
    cv2.imwrite(str(YOLO_DIR / f"map_{saved:03d}.jpg"), map_crop)
    saved += 1

cap.release()
print(f"หั่นภาพแมพสำหรับเทรน YOLO เสร็จแล้ว {saved} รูป ที่โฟลเดอร์: {YOLO_DIR}")
