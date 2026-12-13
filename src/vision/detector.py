import cv2
import numpy as np
import torch
from ultralytics import YOLO


class MinimapDetector:
    def __init__(self, model_path: str = None):
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(model_path)) if model_path else None

    def detect_players_yolo(
        self,
        minimap_img,
        imgsz: int = 1280,
        conf: float = 0.30,
        iou: float = 0.50,
    ):
        """ตรวจจับผู้เล่นทุกคนบนแผนที่ PGC ด้วยโมเดล YOLOv8 v2"""
        if self.model is None:
            raise ValueError("ยังไม่ได้โหลดโมเดล YOLO กรุณาส่ง model_path ตอนสร้าง MinimapDetector")

        h, w = minimap_img.shape[:2]
        results = self.model.predict(
            source=minimap_img,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False,
        )

        detections = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            for idx, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                detections.append({
                    "det_id": idx,
                    "pos_x": cx,
                    "pos_y": cy,
                    "x_norm": round(cx / w, 4),
                    "y_norm": round(cy / h, 4),
                    "conf": round(float(box.conf[0]), 4),
                })
        return detections

    def detect_safe_zone(self, minimap_img):
        """ตรวจจับวงบีบสีขาว (Safe Zone) บนภาพแมพ 1040x1090 คืนค่า (center_x, center_y, radius)"""
        # ย่อลง 0.5x เพื่อให้ HoughCircles ทำงานไวขึ้นและจับเส้นวงใหญ่ได้นิ่งกว่า
        small = cv2.resize(minimap_img, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        _, white_mask = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY)
        blurred = cv2.GaussianBlur(white_mask, (5, 5), 0)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=120,
            param1=60,
            param2=35,
            minRadius=30,
            maxRadius=265,
        )
        if circles is not None:
            cx, cy, r = np.round(circles[0, 0]).astype(int)
            return (int(cx * 2), int(cy * 2), int(r * 2))
        return (None, None, None)
