import cv2
import numpy as np
from src.config import RAW_VIDEO_DIR, ASSETS_DIR, FRAMES_DIR
from src.vision.cropper import VideoCropper

OUT_DIR = ASSETS_DIR / "hud_digits"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def prep_red_2x(roi):
    red = roi[:, :, 2]
    up = cv2.resize(red, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    return np.clip((up - 70.0) * (255.0 / 170.0), 0, 255).astype(np.uint8)


def find_5_segments(norm):
    """สแกนค่า threshold เพื่อแยก [M1, M2, :, S1, S2]"""
    for th in (170, 185, 200, 215, 228, 150):
        for max_gap_px in (0, 1):
            col_counts = (norm > th).sum(axis=0)
            segs = []
            in_seg = False
            start = 0
            for x, c in enumerate(col_counts):
                if c > max_gap_px and not in_seg:
                    in_seg = True
                    start = x
                elif c <= max_gap_px and in_seg:
                    in_seg = False
                    if x - start >= 4:
                        segs.append((start, x))
            if in_seg and len(col_counts) - start >= 4:
                segs.append((start, len(col_counts)))
            if len(segs) == 5:
                return segs, f"th={th}"
    return None, None


def extract_m2_patch(norm, pad: int = 2, target_h: int = 32):
    """ดึงภาพตัวเลขหลักที่ 2 (M2) พร้อมขอบดำรอบตัว และปรับความสูงคงที่"""
    ys = np.where((norm > 120).any(axis=1))[0]
    xs = np.where((norm > 120).any(axis=0))[0]
    if len(ys) < 10 or len(xs) < 40:
        return None, "no_text"

    y1, y2 = int(ys[0]), int(ys[-1]) + 1
    segs, mode = find_5_segments(norm)

    if segs is not None:
        x1, x2 = segs[1]
    else:
        # Fallback: หาจุดเว้าความสว่างต่ำสุดตามสัดส่วนคงที่ของ MM:SS
        bx1, bx2 = int(xs[0]), int(xs[-1]) + 1
        w = bx2 - bx1
        col_sum = norm[y1:y2, :].sum(axis=0)
        l_lo, l_hi = max(bx1 + 4, int(bx1 + 0.18 * w)), int(bx1 + 0.28 * w)
        r_lo, r_hi = int(bx1 + 0.41 * w), min(bx2 - 4, int(bx1 + 0.50 * w))
        x1 = l_lo + int(np.argmin(col_sum[l_lo:l_hi]))
        x2 = r_lo + int(np.argmin(col_sum[r_lo:r_hi]))
        mode = "valley"

    if x2 - x1 < 8:
        return None, "too_narrow"

    H, W = norm.shape
    cy1, cy2 = max(0, y1 - pad), min(H, y2 + pad)
    cx1, cx2 = max(0, x1 - pad), min(W, x2 + pad)
    patch = norm[cy1:cy2, cx1:cx2]

    # วางตรงกลางบนพื้นดำความสูงคงที่ target_h เพื่อคงสัดส่วนเดิมทุกตัวเลข
    ph, pw = patch.shape
    if ph > target_h:
        patch = cv2.resize(patch, (pw, target_h), interpolation=cv2.INTER_AREA)
        ph = target_h
    canvas = np.zeros((target_h, pw), dtype=np.uint8)
    oy = (target_h - ph) // 2
    canvas[oy : oy + ph, :] = patch
    return canvas, mode


def main():
    cropper = VideoCropper(RAW_VIDEO_DIR / "pgc_match.mp4")
    templates = {}

    for minute in range(1, 11):
        digit = minute % 10
        found = False
        last_diag = ""

        for offset in range(10, 48, 4):
            sec = minute * 60 + offset
            cropper.cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * cropper.fps))
            ret, frame = cropper.cap.read()
            if not ret:
                continue

            time_roi = cropper.extract_all_rois(frame)["time"]
            b_minus_r = float((time_roi[:, :, 0].astype(np.float32) - time_roi[:, :, 2].astype(np.float32)).mean())
            if b_minus_r < 20.0:
                last_diag = f"b-r={b_minus_r:.1f}"
                continue

            norm = prep_red_2x(time_roi)
            patch, mode = extract_m2_patch(norm)
            if patch is not None:
                templates[digit] = patch
                cv2.imwrite(str(OUT_DIR / f"{digit}.png"), patch)
                print(f"เก็บเลข {digit} สำเร็จ ({mode} | {patch.shape[1]}x{patch.shape[0]} | วินาที {sec}s)")
                found = True
                break
            last_diag = f"{mode}, red_max={time_roi[:, :, 2].max()}"

        if not found:
            print(f"เตือน: เก็บเลข {digit} ไม่สำเร็จ ({last_diag})")

    cropper.release()

    if len(templates) == 10:
        tiles = []
        for d in range(10):
            t = templates[d]
            pad_w = max(0, 40 - t.shape[1])
            left = pad_w // 2
            right = pad_w - left
            tile = cv2.copyMakeBorder(t, 24, 6, left + 4, right + 4, cv2.BORDER_CONSTANT, value=25)
            cv2.putText(tile, str(d), (tile.shape[1] // 2 - 5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1, cv2.LINE_AA)
            tiles.append(tile)
        preview_path = FRAMES_DIR / "debug_digit_templates.png"
        cv2.imwrite(str(preview_path), np.hstack(tiles))
        print(f"\nสร้างครบทั้ง 10 ตัว! เปิดเช็กภาพได้ที่: {preview_path}")


if __name__ == "__main__":
    main()
