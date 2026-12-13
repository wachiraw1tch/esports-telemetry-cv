from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from src.config import PROCESSED_DIR


def clean_hud_data(hud_df: pd.DataFrame) -> pd.DataFrame:
    """
    ทำความสะอาดข้อมูล HUD ด้วย Domain Constraints ของ PUBG Esports:
    - เติมค่าว่างช่วง Cutscene/Replay ด้วย ffill/bfill
    - กรอง OCR Spike ด้วย Rolling Median
    - บังคับ alive_count & teams_alive ให้ลดลงอย่างเดียว (cummin) และ phase เพิ่มขึ้นอย่างเดียว (cummax)
    """
    df = hud_df.sort_values("timestamp_sec").reset_index(drop=True).copy()

    # เติมเวลาและค่าว่างเบื้องต้น
    df["match_time"] = df["match_time"].ffill().bfill().fillna("00:00")

    alive_raw = df["alive_count"].ffill().bfill().clip(1, 64)
    teams_raw = df["teams_alive"].ffill().bfill().clip(1, 16)
    phase_raw = df["phase"].ffill().bfill().clip(1, 9)

    # กรอง Spike ชั่วคราว 1-2 เฟรมก่อนบังคับความต่อเนื่อง
    alive_med = alive_raw.rolling(window=5, center=True, min_periods=1).median()
    teams_med = teams_raw.rolling(window=5, center=True, min_periods=1).median()
    phase_med = phase_raw.rolling(window=5, center=True, min_periods=1).median()

    df["alive_clean"] = alive_med.cummin().round().astype(int)
    df["teams_clean"] = teams_med.cummin().round().astype(int)
    df["phase_clean"] = phase_med.cummax().round().astype(int)

    # คำนวณจังหวะการน็อก/ตกรอบ (Eliminations) และอัตราการยิงกันต่อนาที
    df["eliminations"] = (-df["alive_clean"].diff().fillna(0)).clip(lower=0).astype(int)
    df["kill_rate_per_min"] = (
        df["eliminations"].rolling(window=60, min_periods=1).sum()
    )

    # Detection Coverage: สัดส่วนผู้เล่นที่ YOLO จับได้เทียบกับจำนวนคนรอดจริง
    df["detection_coverage"] = (
        df["yolo_player_count"] / df["alive_clean"].replace(0, np.nan)
    ).clip(0.0, 1.0)

    return df


def compute_frame_spatial_metrics(players_df: pd.DataFrame) -> pd.DataFrame:
    """
    คำนวณตัวชี้วัดเชิงพื้นที่ (Spatial Telemetry) รายวินาทีจากพิกัดผู้เล่นทั้งหมด:
    - centroid_x/y: ศูนย์กลางมวลของล็อบบี้บนหน้าจอแผนที่
    - spatial_spread: ระยะกระจายตัวเฉลี่ยจากจุดศูนย์กลาง (ยิ่งต่ำยิ่งบีบแน่น)
    - nearest_neighbor_dist: ระยะห่างเฉลี่ยถึงผู้เล่นที่ใกล้ที่สุด (Proxy ความเสี่ยงปะทะ)
    - close_contact_pairs: จำนวนคู่ผู้เล่นที่อยู่ประชิดกันมาก (dist < 0.035)
    """
    rows = []
    for ts, grp in players_df.groupby("timestamp_sec", sort=True):
        coords = grp[["x_norm", "y_norm"]].to_numpy(dtype=np.float64)
        n = len(coords)
        cx, cy = float(coords[:, 0].mean()), float(coords[:, 1].mean())

        if n >= 2:
            diffs_c = coords - np.array([cx, cy])
            spread = float(np.linalg.norm(diffs_c, axis=1).mean())

            # Pairwise Euclidean distance matrix (N <= 64 รันไวมาก)
            dist_mat = np.linalg.norm(
                coords[:, None, :] - coords[None, :, :], axis=-1
            )
            np.fill_diagonal(dist_mat, np.inf)
            nnd = float(dist_mat.min(axis=1).mean())
            iu = np.triu_indices(n, k=1)
            close_pairs = int((dist_mat[iu] < 0.035).sum())
        else:
            spread = np.nan
            nnd = np.nan
            close_pairs = 0

        rows.append({
            "timestamp_sec": ts,
            "centroid_x": round(cx, 4),
            "centroid_y": round(cy, 4),
            "spatial_spread": round(spread, 4) if not np.isnan(spread) else np.nan,
            "nearest_neighbor_dist": round(nnd, 4) if not np.isnan(nnd) else np.nan,
            "close_contact_pairs": close_pairs,
        })

    return pd.DataFrame(rows)



def detect_hotspots_dbscan(
    pts_df: pd.DataFrame,
    eps: float = 0.06,
    min_samples: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    จัดกลุ่มพื้นที่ปะทะ/จุดรวมพลหนาแน่นด้วย DBSCAN บนพิกัด Normalized (0-1)
    คืนค่า (pts_with_cluster, cluster_summary)
    """
    if pts_df.empty:
        return pts_df.assign(cluster_id=pd.Series(dtype=int)), pd.DataFrame()

    df = pts_df.copy()
    coords = df[["x_norm", "y_norm"]].to_numpy(dtype=np.float64)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(coords)
    df["cluster_id"] = labels

    clustered = df[df["cluster_id"] != -1]
    if clustered.empty:
        return df, pd.DataFrame()

    summary = (
        clustered.groupby("cluster_id", as_index=False)
        .agg(
            points=("det_id", "count"),
            center_x=("pos_x", "mean"),
            center_y=("pos_y", "mean"),
            avg_conf=("conf", "mean"),
        )
        .sort_values("points", ascending=False)
        .reset_index(drop=True)
    )
    return df, summary


def compute_phase_summary(hud_df: pd.DataFrame) -> pd.DataFrame:
    """สรุปสถิติเชิงยุทธวิธีแยกตามแต่ละ Phase ของแมตช์"""
    rows = []
    for phase, grp in hud_df.groupby("phase_clean", sort=True):
        active = grp[grp["yolo_player_count"] > 0]
        duration_sec = int(grp["timestamp_sec"].max() - grp["timestamp_sec"].min()) + 1
        elims = int(grp["eliminations"].sum())
        kills_per_min = elims / max(duration_sec / 60.0, 1e-6)

        rows.append({
            "Phase": int(phase),
            "Duration (s)": duration_sec,
            "Start Alive": int(grp["alive_clean"].iloc[0]),
            "End Alive": int(grp["alive_clean"].iloc[-1]),
            "Eliminations": elims,
            "Kills / Min": round(kills_per_min, 2),
            "Avg YOLO Recall (%)": round(
                float(active["detection_coverage"].mean() * 100.0), 1
            ) if not active.empty else 0.0,
            "Avg Spread": round(float(grp["spatial_spread"].mean()), 4)
            if grp["spatial_spread"].notna().any() else np.nan,
            "Avg Nearest-Neighbor": round(float(grp["nearest_neighbor_dist"].mean()), 4)
            if grp["nearest_neighbor_dist"].notna().any() else np.nan,
        })

    return pd.DataFrame(rows)


def load_and_prepare_telemetry(
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """โหลด CSV ทั้ง 2 ไฟล์ -> คลีน HUD -> ผสาน Spatial Metrics ให้พร้อมเข้า Dashboard"""
    hud_path = processed_dir / "match_hud.csv"
    players_path = processed_dir / "player_detections.csv"

    if not hud_path.exists() or not players_path.exists():
        raise FileNotFoundError(
            f"ไม่พบไฟล์ CSV ใน {processed_dir} กรุณารัน python pipeline_runner.py ก่อน"
        )

    hud_raw = pd.read_csv(hud_path)
    players_raw = pd.read_csv(players_path)

    hud_clean = clean_hud_data(hud_raw)
    spatial_df = compute_frame_spatial_metrics(players_raw)
    hud_enriched = hud_clean.merge(spatial_df, on="timestamp_sec", how="left")

    # ซิงก์ค่า HUD ที่คลีนแล้วกลับไปใส่ตารางพิกัดผู้เล่น
    players_enriched = players_raw.drop(
        columns=["phase", "teams_alive", "alive_count"], errors="ignore"
    ).merge(
        hud_enriched[
            ["timestamp_sec", "phase_clean", "teams_clean", "alive_clean", "match_time"]
        ],
        on="timestamp_sec",
        how="left",
    )

    return hud_enriched, players_enriched
