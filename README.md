# PUBG Esports Telemetry & Tactical Analyzer (CV Pipeline)

An end-to-end computer vision and spatial analytics pipeline that extracts player coordinates, match HUD state (`Teams`, `Alive`, `Phase`, `Time`), and tactical spatial metrics from full-length PUBG Esports broadcast footage (`pgc_match.mp4`, 29.1 min), served through an interactive Streamlit dashboard.

![Dashboard Preview](docs/dashboard_replay.png)

### Phase Spatial Density & DBSCAN Hotspots
![Phase Heatmap](docs/dashboard_heatmap.png)

## Key Engineering Highlights

1. **Active Learning Object Detection (`YOLOv8s`)**
   * Trained a custom player icon detector on broadcast minimaps across full-map and zoomed-in late-game phases.
   * **Problem solved:** Initial v1 model (`8 images`, `120 epochs`) struggled with dark-colored team icons (e.g., T1, SP, SE, RS) blending into dark terrain during early phases (`mAP50 ~0.59`).
   * **Solution:** Built an automated pre-labeling loop (`auto_label.py`) to mine early/mid-game hard examples, refined annotations in Roboflow (`18 images`), scaled inference/training resolution to `1280px`, and applied aggressive HSV augmentation (`hsv_h=0.15`, `hsv_v=0.45`) over `300 epochs`.
   * **Result:** Boosted `mAP50` from **0.59 → 0.89**, `mAP50-95` from **0.21 → 0.41**, and `Precision` to **>0.90**, achieving **84.6% average detection coverage** across active ground frames (`61,446` tracked detections).

2. **Domain-Specific HUD Extraction (EasyOCR → Red-Channel Template Matching)**
   * **Problem solved:** General-purpose EasyOCR suffered from domain shift on stretched esports broadcast typography, frequently misreading `6` as `8`/`0` and dropping single-digit `Phase` values.
   * **Solution:** Replaced EasyOCR with a custom Red-Channel isolator + Sliding-Window Template Matcher with 1D Non-Maximum Suppression (`build_hud_templates.py`, `src/vision/ocr_reader.py`).
   * **Result:** Eliminated `5/6/8` digit confusion, achieved **99.77% raw frame completeness** (`1,742 / 1,746` frames), and sped up HUD extraction by >10x.

3. **Domain-Constrained Data Cleaning & Spatial Analytics**
   * Applied rolling-median spike filtering and Battle Royale monotonic constraints (`cummin` for `alive_count`/`teams_alive`, `cummax` for `phase`) to guarantee physically valid survival curves.
   * Engineered per-frame spatial telemetry: **Lobby Centroid**, **Spatial Spread**, **Mean Nearest-Neighbor Distance**, **Close-Contact Pairs**, and **DBSCAN Contested Hotspots**.

---

## Model & Pipeline Benchmarks

| Metric | YOLOv8s v1 (Baseline) | YOLOv8s v2 (Active Learning + HSV + 1280px) |
| :--- | :---: | :---: |
| Training Images | 8 | 18 |
| Epochs | 120 | 300 |
| **mAP50** | ~0.59 | **~0.89** |
| **mAP50-95** | ~0.21 | **~0.41** |
| **Precision** | ~0.65 | **0.90–0.94** |
| **Recall** | ~0.55 | **0.80–0.85** |

![Training Curves](docs/training_curves.png)

### Full-Match Extraction Summary (`29.1 min` @ `1.0s` interval)
* **Frames Processed:** `1,746` | **Total Player Detections:** `61,446`
* **Total Eliminations Tracked:** `60` (`64 → 4` players)
* **Bloodiest Phase:** `Phase 5` (`15` eliminations)
* **Avg YOLO Coverage (Active Ground):** `84.6%`

---

## System Architecture

```text
Broadcast Video (1080p, 29.1m)
   │
   ├──► VideoCropper (src/vision/cropper.py)
   │       ├── Minimap ROI (1040x1090) ──► YOLOv8s v2 (imgsz=1280) ──► player_detections.csv
   │       └── HUD ROIs (Teams/Alive/Phase/Time) ──► Red-Channel Template Matcher ──► match_hud.csv
   │
   └──► Analytics & Cleaning (src/analytics/spatial_metrics.py)
           ├── Monotonic HUD Cleaning & Kill-Rate Calculation
           ├── Pairwise Spatial Compression & DBSCAN Hotspot Clustering
           └── Streamlit Tactical Dashboard (app.py)


esports-telemetry-cv/
├── app.py                        # 4-tab Streamlit Tactical Dashboard
├── pipeline_runner.py            # Main video-to-CSV telemetry extractor
├── train_yolo.py                 # YOLOv8s v2 training script
├── auto_label.py                 # Active learning pre-labeling utility
├── build_hud_templates.py        # Automated HUD digit template builder (0-9)
├── assets/hud_digits/            # Extracted broadcast HUD digit templates
├── data/processed/               # Extracted telemetry CSVs (match_hud, player_detections)
├── models/pubg_player_v2.pt      # Trained YOLOv8s v2 weights
└── src/
    ├── config.py                 # Paths & ROI coordinates
    ├── vision/
    │   ├── cropper.py            # Frame sampling & ROI extraction
    │   ├── detector.py           # YOLOv8 inference & Safe Zone detector
    │   └── ocr_reader.py         # Red-channel sliding-window template matcher
    └── analytics/
        └── spatial_metrics.py    # HUD cleaning, spatial metrics & DBSCAN clustering


# 1. Clone repository & install dependencies
git clone [https://github.com/](https://github.com/)<your-username>/esports-telemetry-cv.git
cd esports-telemetry-cv
pip install -r requirements.txt

# 2. Launch the interactive dashboard (uses pre-extracted CSVs in data/processed/)
streamlit run app.py


python pipeline_runner.py --video pgc_match.mp4 --interval 1.0


Roadmap (v2.0)
Multi-object tracking (ByteTrack) for player trajectory reconstruction across frames.
Team-level color/icon classification to compute squad-vs-squad engagement graphs.
Map-scale homography calibration to unify early-game and zoomed late-game coordinates onto a single world-space grid.