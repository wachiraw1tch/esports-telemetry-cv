import cv2
import numpy as np
from src.config import ASSETS_DIR


class TelemetryOCR:
    def __init__(self, use_gpu: bool = True, templates_dir=None):
        t_dir = templates_dir or (ASSETS_DIR / "hud_digits")
        self.templates = {}
        for d in range(10):
            p = t_dir / f"{d}.png"
            if p.exists():
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    self.templates[d] = img

        if len(self.templates) < 10:
            raise FileNotFoundError(
                f"ไม่พบไฟล์ Template ตัวเลขครบ 0-9 ใน {t_dir} กรุณารัน python build_hud_templates.py ก่อน"
            )

    def _is_hud_visible(self, img) -> bool:
        diff = img[:, :, 0].astype(np.float32) - img[:, :, 2].astype(np.float32)
        return float(diff.mean()) >= 20.0

    def _preprocess_roi(self, img):
        if not self._is_hud_visible(img):
            return None
        red = img[:, :, 2]
        up = cv2.resize(red, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC).astype(np.float32)
        norm = np.clip((up - 70.0) * (255.0 / 170.0), 0, 255).astype(np.uint8)
        if norm.max() < 140:
            return None
        return cv2.copyMakeBorder(norm, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=0)

    def _detect_digits(self, img, min_score: float = 0.68, min_dx: float = 14.0):
        """กวาดหาตัวเลข 0-9 ทั้ง ROI ด้วย matchTemplate + 1D NMS (ไม่พังแม้ตัวเลขติดกัน)"""
        proc = self._preprocess_roi(img)
        if proc is None:
            return []

        candidates = []
        ph, pw = proc.shape
        for d, tmpl in self.templates.items():
            th, tw = tmpl.shape
            if ph < th or pw < tw:
                continue
            res = cv2.matchTemplate(proc, tmpl, cv2.TM_CCOEFF_NORMED)
            col_scores = res.max(axis=0)
            n = len(col_scores)

            for x in range(n):
                s = float(col_scores[x])
                if s < min_score:
                    continue
                left_ok = (x == 0) or (s >= col_scores[x - 1])
                right_ok = (x == n - 1) or (s > col_scores[x + 1])
                if left_ok and right_ok:
                    candidates.append((s, x + tw / 2.0, d))

        # 1D Non-Maximum Suppression: เก็บตัวที่คะแนนสูงสุดในแต่ละช่องตำแหน่ง
        candidates.sort(key=lambda item: item[0], reverse=True)
        kept = []
        for s, xc, d in candidates:
            if all(abs(xc - k_xc) >= min_dx for _, k_xc, _ in kept):
                kept.append((s, xc, d))

        kept.sort(key=lambda item: item[1])  # เรียงจากซ้ายไปขวา
        return kept

    def read_number(self, img, min_val: int, max_val: int):
        dets = self._detect_digits(img, min_score=0.68)
        if not dets:
            return None
        text = "".join(str(d) for _, _, d in dets)
        val = int(text)
        return val if min_val <= val <= max_val else None

    def read_time(self, img):
        dets = self._detect_digits(img, min_score=0.65)
        if len(dets) > 4:
            # กรณีมีจุดรบกวนติดมา ให้คัดเฉพาะ 4 ตัวเลขที่คะแนนสูงสุดแล้วเรียงซ้ายไปขวา
            dets = sorted(sorted(dets, key=lambda x: x[0], reverse=True)[:4], key=lambda x: x[1])
        if len(dets) != 4:
            return None
        mm = dets[0][2] * 10 + dets[1][2]
        ss = dets[2][2] * 10 + dets[3][2]
        if 0 <= mm <= 45 and 0 <= ss <= 59:
            return f"{mm:02d}:{ss:02d}"
        return None

    def read_hud(self, rois: dict) -> dict:
        return {
            "teams_alive": self.read_number(rois["teams"], 1, 16),
            "alive_count": self.read_number(rois["alive"], 1, 64),
            "phase": self.read_number(rois["phase"], 1, 9),
            "match_time": self.read_time(rois["time"]),
        }
