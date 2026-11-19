from src.config import RAW_VIDEO_DIR, FRAMES_DIR
from src.vision.cropper import VideoCropper

def test_cropping():
    video_file = RAW_VIDEO_DIR / "my_replay.mp4"
    
    if not video_file.exists():
        print(f"ยังไม่มีไฟล์วิดีโอที่: {video_file}")
        print("กรุณานำคลิป .mp4 มาวางใน data/raw_videos/ แล้วตั้งชื่อว่า my_replay.mp4 ครับ")
        return

    cropper = VideoCropper(video_file)
    print(f"โหลดวิดีโอสำเร็จ! ความละเอียด: {cropper.width}x{cropper.height} | FPS: {cropper.fps}")

    # 1. วาดกรอบสีเขียวทับภาพเต็มที่วินาทีที่ 10 เพื่อเช็กว่าพิกัดตรงกับ UI เกมไหม
    cropper.preview_debug_frame(target_sec=10, output_name="debug_roi_check.jpg")

    # 2. ลองหั่นภาพจริงออกมาเซฟดู 1 ชุด
    cropper.cap.set(1, int(10 * cropper.fps)) # ข้ามไปวินาทีที่ 10
    ret, frame = cropper.cap.read()
    if ret:
        rois = cropper.extract_all_rois(frame)
        import cv2
        cv2.imwrite(str(FRAMES_DIR / "sample_minimap.jpg"), rois["minimap"])
        cv2.imwrite(str(FRAMES_DIR / "sample_alive.jpg"), rois["alive"])
        cv2.imwrite(str(FRAMES_DIR / "sample_killfeed.jpg"), rois["killfeed"])
        print("บันทึกภาพตัวอย่างที่หั่นแล้วไว้ในโฟลเดอร์ data/frames/ เรียบร้อย!")

    cropper.release()

if __name__ == "__main__":
    test_cropping()