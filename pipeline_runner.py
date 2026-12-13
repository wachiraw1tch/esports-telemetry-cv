import argparse
import time
import pandas as pd

import src.config as cfg
from src.vision.cropper import VideoCropper
from src.vision.detector import MinimapDetector
from src.vision.ocr_reader import TelemetryOCR

YOLO_MODEL_PATH = getattr(
    cfg, "YOLO_MODEL_PATH", cfg.BASE_DIR / "models" / "pubg_player_v2.pt"
)


def run_pipeline(
    video_name: str = "pgc_match.mp4",
    interval_sec: float = cfg.SAMPLE_INTERVAL_SEC,
    conf: float = 0.30,
    iou: float = 0.50,
    imgsz: int = 1280,
    max_sec: float | None = None,
):
    video_path = cfg.RAW_VIDEO_DIR / video_name
    if not video_path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์วิดีโอ: {video_path}")
    if not YOLO_MODEL_PATH.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์โมเดล YOLO: {YOLO_MODEL_PATH}")

    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    cropper = VideoCropper(video_path)
    detector = MinimapDetector(model_path=YOLO_MODEL_PATH)
    ocr = TelemetryOCR(use_gpu=True)

    fps = cropper.fps or 30.0
    total_duration = cropper.total_frames / fps
    target_duration = min(total_duration, max_sec) if max_sec else total_duration
    step_frames = max(1, int(round(fps * interval_sec)))

    hud_records = []
    player_records = []

    print(
        f"เริ่มสกัด Telemetry จาก {video_name} "
        f"(FPS: {fps:.2f} | ยาว: {total_duration/60:.1f} นาที | "
        f"ดึงทุก {interval_sec}s | โมเดล: {YOLO_MODEL_PATH.name})"
    )

    t0 = time.time()
    frame_idx = 0
    sampled_count = 0

    try:
        while True:
            # ใช้ grab() ข้ามเฟรมที่ไม่ต้องการ ทำให้รันจบคลิป 29 นาทีไวขึ้นมาก
            grabbed = cropper.cap.grab()
            if not grabbed:
                break

            timestamp_sec = frame_idx / fps
            if max_sec is not None and timestamp_sec > max_sec:
                break

            if frame_idx % step_frames == 0:
                ret, frame = cropper.cap.retrieve()
                if not ret:
                    break

                ts = round(timestamp_sec, 2)
                rois = cropper.extract_all_rois(frame)

                # 1. YOLO ตรวจจับผู้เล่น + HoughCircles จับ Safe Zone
                detections = detector.detect_players_yolo(
                    rois["minimap"], imgsz=imgsz, conf=conf, iou=iou
                )
                zone_x, zone_y, zone_r = detector.detect_safe_zone(rois["minimap"])

                # 2. EasyOCR อ่าน HUD ทั้ง 4 ค่า
                hud = ocr.read_hud(rois)

                # 3. เก็บตารางระดับเฟรม (HUD + สรุปจำนวนคน)
                hud_records.append({
                    "timestamp_sec": ts,
                    "phase": hud["phase"],
                    "match_time": hud["match_time"],
                    "teams_alive": hud["teams_alive"],
                    "alive_count": hud["alive_count"],
                    "yolo_player_count": len(detections),
                    "zone_x": zone_x,
                    "zone_y": zone_y,
                    "zone_r": zone_r,
                })

                # 4. เก็บตารางพิกัดผู้เล่นรายจุด (พร้อม phase/zone ไว้ filter บน Dashboard)
                for det in detections:
                    player_records.append({
                        "timestamp_sec": ts,
                        "det_id": det["det_id"],
                        "pos_x": det["pos_x"],
                        "pos_y": det["pos_y"],
                        "x_norm": det["x_norm"],
                        "y_norm": det["y_norm"],
                        "conf": det["conf"],
                        "phase": hud["phase"],
                        "teams_alive": hud["teams_alive"],
                        "alive_count": hud["alive_count"],
                        "zone_x": zone_x,
                        "zone_y": zone_y,
                        "zone_r": zone_r,
                    })

                sampled_count += 1
                if sampled_count == 1 or sampled_count % 10 == 0:
                    elapsed = time.time() - t0
                    pct = min(100.0, (timestamp_sec / max(target_duration, 1e-6)) * 100)
                    eta = (elapsed / pct) * (100 - pct) if pct > 0 else 0
                    print(
                        f"[{pct:5.1f}% | {ts:6.1f}s] "
                        f"YOLO: {len(detections):2d} | Alive: {str(hud['alive_count']):>4} | "
                        f"Teams: {str(hud['teams_alive']):>4} | Phase: {str(hud['phase']):>4} | "
                        f"Time: {str(hud['match_time']):>5} | ETA: {eta:4.0f}s"
                    )

            frame_idx += 1

    except KeyboardInterrupt:
        print("\nหยุดรันกลางคัน — กำลังเซฟข้อมูลที่สกัดได้ถึงตอนนี้...")
    finally:
        cropper.release()

    # เซฟแยก 2 ไฟล์ CSV
    hud_csv = cfg.PROCESSED_DIR / "match_hud.csv"
    players_csv = cfg.PROCESSED_DIR / "player_detections.csv"

    df_hud = pd.DataFrame(hud_records)
    df_players = pd.DataFrame(player_records)

    df_hud.to_csv(hud_csv, index=False)
    df_players.to_csv(players_csv, index=False)

    total_time = time.time() - t0
    print(f"\nเสร็จสิ้นใน {total_time:.1f} วินาที!")
    print(f" - HUD CSV     : {hud_csv} ({len(df_hud):,} แถว)")
    print(f" - Players CSV : {players_csv} ({len(df_players):,} แถว)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PUBG PGC Telemetry Extraction Pipeline")
    parser.add_argument("--video", default="pgc_match.mp4", help="ชื่อไฟล์วิดีโอใน data/raw_videos/")
    parser.add_argument("--interval", type=float, default=cfg.SAMPLE_INTERVAL_SEC, help="ดึงข้อมูลทุกกี่วินาที")
    parser.add_argument("--conf", type=float, default=0.30, help="YOLO confidence threshold")
    parser.add_argument("--max-sec", type=float, default=None, help="จำกัดเวลารันสำหรับเทสต์ (วินาที)")
    args = parser.parse_args()

    run_pipeline(
        video_name=args.video,
        interval_sec=args.interval,
        conf=args.conf,
        max_sec=args.max_sec,
    )
