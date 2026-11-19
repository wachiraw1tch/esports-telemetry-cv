import cv2
from pathlib import Path
from src.config import (
    MINIMAP_ROI, ALIVE_ROI, KILLFEED_ROI,
    FRAMES_DIR, SAMPLE_INTERVAL_SEC,
)


class VideoCropper:
    def __init__(self, video_path: str):
        self.video_path = str(video_path)
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"can not open file video: {self.video_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration_sec = self.total_frames / self.fps

        if (self.width, self.height) != (1920, 1080):
            print(f"คำเตือน: คลิปคือ {self.width}x{self.height} "
                  f"แต่ ROI ใน config.py ตั้งไว้สำหรับ 1920x1080")

    def crop_roi(self, frame, roi: tuple):
        """ตัดภาพตามพิกัด (y1, y2, x1, x2)"""
        y1, y2, x1, x2 = roi
        return frame[y1:y2, x1:x2]

    def extract_all_rois(self, frame):
        """คืนภาพที่ตัดแล้วทั้ง 3 ส่วนเป็น Dictionary"""
        return {
            "minimap": self.crop_roi(frame, MINIMAP_ROI),
            "alive": self.crop_roi(frame, ALIVE_ROI),
            "killfeed": self.crop_roi(frame, KILLFEED_ROI),
        }

    def iter_frames(self, interval_sec: float = SAMPLE_INTERVAL_SEC):
        """
        Generator คืนค่า (timestamp_sec, frame) ทุก interval_sec วินาที
        ใช้ grab() ข้ามเฟรมระหว่างทาง เร็วกว่า set(POS_FRAMES) ซ้ำๆ
        """
        step = max(1, int(round(self.fps * interval_sec)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        idx = 0
        while True:
            if idx % step == 0:
                ret, frame = self.cap.read()
                if not ret:
                    break
                yield idx / self.fps, frame
            else:
                if not self.cap.grab():
                    break
            idx += 1

    def save_roi_frames(self, rois=("minimap",), interval_sec: float = SAMPLE_INTERVAL_SEC):
        """บันทึกภาพ ROI ลง data/frames/<ชื่อ ROI>/ สำหรับทำ Dataset บน Roboflow"""
        stem = Path(self.video_path).stem
        for name in rois:
            (FRAMES_DIR / name).mkdir(parents=True, exist_ok=True)

        count = 0
        for t, frame in self.iter_frames(interval_sec):
            crops = self.extract_all_rois(frame)
            for name in rois:
                out = FRAMES_DIR / name / f"{stem}_{int(t):05d}.jpg"
                cv2.imwrite(str(out), crops[name])
            count += 1
        print(f"บันทึกแล้ว {count} เฟรม -> {FRAMES_DIR}")
        return count

    def preview_debug_frame(self, target_sec: int = 60, output_name: str = "debug_roi.jpg"):
        """วาดกรอบสีเขียวทับเฟรมที่วินาทีที่กำหนด เพื่อเช็กว่า ROI ตรงกับ UI ในเกม"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_sec * self.fps))
        ret, frame = self.cap.read()
        if not ret:
            print("ไม่สามารถดึงเฟรมที่ต้องการได้ (คลิปอาจสั้นกว่าวินาทีที่ระบุ)")
            return

        debug_img = frame.copy()
        for name, (y1, y2, x1, x2) in [
            ("MINIMAP", MINIMAP_ROI),
            ("ALIVE", ALIVE_ROI),
            ("KILLFEED", KILLFEED_ROI),
        ]:
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(debug_img, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        save_path = FRAMES_DIR / output_name
        cv2.imwrite(str(save_path), debug_img)
        print(f"บันทึกภาพเช็กกรอบไว้ที่: {save_path}")

    def release(self):
        self.cap.release()