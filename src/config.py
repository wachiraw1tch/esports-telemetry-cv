from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR = BASE_DIR / "data" / "raw_videos"
FRAMES_DIR = BASE_DIR / "data" / "frames"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"
YOLO_MODEL_PATH = MODELS_DIR / "pubg_player_v2.pt"

MINIMAP_ROI = (0, 1040, 415, 1505)

TEAMS_ROI   = (1048, 1078, 720, 775)    # เฉพาะเลข 16
ALIVE_ROI   = (1048, 1078, 885, 955)    # เฉพาะเลข 57
PHASE_ROI   = (1048, 1078, 1070, 1130)  # เฉพาะเลข 4
TIME_ROI    = (1048, 1078, 1225, 1310)  

SAMPLE_INTERVAL_SEC = 1.0
