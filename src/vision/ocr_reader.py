import cv2
import easyocr
import re

class TelemetryOCR:
    def __init__(self, use_gpu: bool = True):
        # โหลดโมเดลอ่านภาษาอังกฤษ/ตัวเลข โดยรันบนการ์ดจอ RTX 4050 (gpu=True)
        self.reader = easyocr.Reader(['en'], gpu=use_gpu, verbose=False)

    def read_alive_count(self, alive_img) -> int:
        """อ่านตัวเลขผู้เล่นที่เหลือรอด (Alive) จากภาพมุมขวาบน"""
        # ขยายภาพขึ้น 2 เท่าและทำเป็นขาว-ดำ เพื่อให้ OCR อ่านตัวเลขฟอนต์เกมได้แม่นยำขึ้น
        gray = cv2.cvtColor(alive_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        _, thresh = cv2.threshold(resized, 180, 255, cv2.THRESH_BINARY)

        # บังคับให้อ่านเฉพาะตัวเลข 0-9 เท่านั้น (allowlist)
        results = self.reader.readtext(thresh, allowlist='0123456789', detail=0)
        
        if results:
            digits = re.sub(r'\D', '', "".join(results))
            if digits.isdigit():
                val = int(digits)
                # กรองค่าที่เป็นไปได้ในเกม PUBG (1 ถึง 100 คน)
                if 1 <= val <= 100:
                    return val
        return None