import cv2
from src.config import (
    MINIMAP_ROI, TEAMS_ROI, ALIVE_ROI, PHASE_ROI, TIME_ROI, FRAMES_DIR
)

class VideoCropper:
    def __init__(self, video_path: str):
        self.video_path = str(video_path)
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"ไม่สามารถเปิดไฟล์วิดีโอได้: {self.video_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def crop_roi(self, frame, roi: tuple):
        y1, y2, x1, x2 = roi
        return frame[y1:y2, x1:x2]

    def extract_all_rois(self, frame):
        if frame.shape[1] != 1920 or frame.shape[0] != 1080:
            frame = cv2.resize(frame, (1920, 1080))
        return {
            "minimap": self.crop_roi(frame, MINIMAP_ROI),
            "teams":   self.crop_roi(frame, TEAMS_ROI),
            "alive":   self.crop_roi(frame, ALIVE_ROI),
            "phase":   self.crop_roi(frame, PHASE_ROI),
            "time":    self.crop_roi(frame, TIME_ROI),
        }

    def release(self):
        self.cap.release()
