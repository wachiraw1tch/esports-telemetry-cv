import cv2
import numpy as np
from ultralytics import YOLO

class MinimapDetector:
    def __init__(self, model_path: str = None):
       
        self.model = YOLO(model_path) if model_path else None
        
        # ช่วงสี HSV ของไอคอนผู้เล่น 4 คนในทีมบน Minimap ของ PUBG
        self.player_colors_hsv = {
            "P1_Yellow": ((20, 150, 150), (35, 255, 255)),
            "P2_Orange": ((8, 150, 150), (19, 255, 255)),
            "P3_Blue":   ((95, 150, 150), (125, 255, 255)),
            "P4_Green":  ((40, 150, 150), (85, 255, 255)),
        }

    def detect_players_by_color(self, minimap_img):
        """ค้นหาพิกัด (X, Y) ของผู้เล่นจากสีไอคอนบน Minimap"""
        hsv = cv2.cvtColor(minimap_img, cv2.COLOR_BGR2HSV)
        positions = {}

        for player_id, (lower, upper) in self.player_colors_hsv.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            # หาเส้นขอบ (Contours) ของจุดสีที่เจอ
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # เลือกก้อนสีที่ใหญ่ที่สุด (กัน Noise จุดเล็กๆ)
                largest = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest) > 5:  # ขนาดจุดต้องใหญ่กว่า 5 พิกเซล
                    M = cv2.moments(largest)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        positions[player_id] = (cx, cy)
        return positions

    def detect_safe_zone(self, minimap_img):
        """ตรวจจับวงบีบสีขาว (Safe Zone) ด้วย HoughCircles คืนค่า (center_x, center_y, radius)"""
        gray = cv2.cvtColor(minimap_img, cv2.COLOR_BGR2GRAY)
        # กรองเอาเฉพาะเส้นสีขาวสว่างๆ (ค่าความสว่าง > 230)
        _, white_mask = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)
        blurred = cv2.GaussianBlur(white_mask, (5, 5), 0)

        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=50,
            param1=50, param2=25, minRadius=15, maxRadius=200
        )
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            cx, cy, r = circles[0]  # เอาวงกลมที่ชัดเจนที่สุด
            return (int(cx), int(cy), int(r))
        return (None, None, None)