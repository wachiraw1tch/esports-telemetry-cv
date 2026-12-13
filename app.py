import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.config import MINIMAP_ROI, PROCESSED_DIR, RAW_VIDEO_DIR
from src.analytics.spatial_metrics import (
    compute_phase_summary,
    detect_hotspots_dbscan,
    load_and_prepare_telemetry,
)

st.set_page_config(
    page_title="PUBG Esports Telemetry & Tactical Analyzer",
    page_icon="🎯",
    layout="wide",
)

MINIMAP_H = MINIMAP_ROI[1] - MINIMAP_ROI[0]  # 1040
MINIMAP_W = MINIMAP_ROI[3] - MINIMAP_ROI[2]  # 1090
VIDEO_PATH = RAW_VIDEO_DIR / "pgc_match.mp4"


@st.cache_data(show_spinner="กำลังโหลดและประมวลผลข้อมูล Telemetry...")
def get_telemetry():
    return load_and_prepare_telemetry(PROCESSED_DIR)


@st.cache_data(show_spinner=False, max_entries=64)
def get_minimap_frame(timestamp_sec: float, scale: float = 0.5):
    """ดึงภาพแผนที่จริงจากคลิปที่วินาทีที่เลือก (ย่อครึ่งหนึ่งให้โหลดบนเว็บไว)"""
    if not VIDEO_PATH.exists():
        return None
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(timestamp_sec * fps)))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    if frame.shape[1] != 1920 or frame.shape[0] != 1080:
        frame = cv2.resize(frame, (1920, 1080))
    y1, y2, x1, x2 = MINIMAP_ROI
    crop = frame[y1:y2, x1:x2]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    if scale != 1.0:
        rgb = cv2.resize(
            rgb,
            (int(MINIMAP_W * scale), int(MINIMAP_H * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def add_minimap_background(fig: go.Figure, rgb_img):
    """วางภาพ Minimap ลงใต้เลเยอร์กราฟด้วยสเกลพิกัดตรงกับ 1090x1040 เป๊ะ"""
    if rgb_img is not None:
        h_s, w_s = rgb_img.shape[:2]
        fig.add_trace(
            go.Image(
                z=rgb_img,
                x0=0,
                y0=0,
                dx=MINIMAP_W / w_s,
                dy=MINIMAP_H / h_s,
                hoverinfo="skip",
            )
        )
    fig.update_xaxes(
        range=[0, MINIMAP_W], showgrid=False, zeroline=False, visible=False
    )
    fig.update_yaxes(
        range=[MINIMAP_H, 0],
        showgrid=False,
        zeroline=False,
        visible=False,
        scaleanchor="x",
        scaleratio=1,
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=70, b=0),
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font=dict(color="#f8fafc"),
        title=dict(font=dict(color="#f8fafc", size=16), y=0.98),
        legend=dict(
            font=dict(color="#f8fafc"),
            bgcolor="rgba(14, 17, 23, 0.7)",
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
        ),
        height=660,
    )



def main():
    st.title("🎯 PUBG Esports Tactical & Telemetry Analyzer")
    st.caption(
        "Computer Vision Pipeline: Custom YOLOv8s (mAP50 ~0.89) + Red-Channel Template HUD Reader + Spatial Analytics"
    )

    hud_df, players_df = get_telemetry()
    phase_summary = compute_phase_summary(hud_df)

    # ---------- Sidebar Controls ----------
    st.sidebar.header("⚙️ Analytical Controls")
    min_conf = st.sidebar.slider(
        "YOLO Confidence Threshold", 0.30, 0.75, 0.30, 0.05
    )
    dbscan_eps = st.sidebar.slider(
        "DBSCAN Radius (eps)", 0.02, 0.12, 0.055, 0.005,
        help="รัศมีการรวมกลุ่มผู้เล่นบนสเกล 0-1 (ค่าน้อย = จับเฉพาะไฟต์ระยะประชิด)"
    )
    dbscan_min_samples = st.sidebar.slider(
        "DBSCAN Min Players (Replay)", 2, 8, 4, 1,
        help="จำนวนผู้เล่นขั้นต่ำในการนับเป็นจุดปะทะ (Contested Cluster)"
    )
    show_raw_hud = st.sidebar.checkbox(
        "แสดงค่า Raw OCR เทียบกับ Cleaned HUD", value=False
    )

    filtered_players = players_df[players_df["conf"] >= min_conf]

    # ---------- Top KPI Cards ----------
    active_ground = hud_df[
        (hud_df["timestamp_sec"] >= 90) & (hud_df["yolo_player_count"] > 0)
    ]
    avg_recall = (
        active_ground["detection_coverage"].mean() * 100.0
        if not active_ground.empty else 0.0
    )
    total_elims = int(hud_df["eliminations"].sum())
    peak_phase_row = phase_summary.loc[phase_summary["Eliminations"].idxmax()]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Match Duration", f"{hud_df['timestamp_sec'].max() / 60:.1f} min")
    c2.metric("Total Eliminations", f"{total_elims}")
    c3.metric(
        "Bloodiest Phase",
        f"Phase {int(peak_phase_row['Phase'])}",
        f"{int(peak_phase_row['Eliminations'])} kills",
    )
    c4.metric("Avg YOLO Coverage", f"{avg_recall:.1f}%")
    c5.metric("Tracked Detections", f"{len(filtered_players):,}")

    # ---------- 4 Dashboard Tabs ----------
    tab1, tab2, tab3, tab4 = st.tabs([
        "🕹️ Tactical Replay & Clusters",
        "🔥 Phase Spatial Heatmap",
        "📈 Pacing & Proximity Analytics",
        "📊 Phase Summary & Data Export",
    ])

    # ==================== TAB 1: TACTICAL REPLAY ====================
    with tab1:
        timestamps = hud_df["timestamp_sec"].tolist()
        default_ts = 900.0 if 900.0 in timestamps else timestamps[len(timestamps) // 2]
        selected_ts = st.select_slider(
            "เลื่อนเวลาของแมตช์ (Timestamp วินาที)",
            options=timestamps,
            value=default_ts,
        )

        row = hud_df[hud_df["timestamp_sec"] == selected_ts].iloc[0]
        frame_pts = filtered_players[filtered_players["timestamp_sec"] == selected_ts]
        clustered_pts, cluster_sum = detect_hotspots_dbscan(
            frame_pts, eps=dbscan_eps, min_samples=dbscan_min_samples
        )

        col_map, col_info = st.columns([2.2, 1])

        with col_map:
            rgb_img = get_minimap_frame(selected_ts)
            fig = go.Figure()
            add_minimap_background(fig, rgb_img)

            if not clustered_pts.empty:
                # กลุ่มผู้เล่นแยกเดี่ยว / Scout (Noise = -1)
                iso = clustered_pts[clustered_pts["cluster_id"] == -1]
                if not iso.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=iso["pos_x"],
                            y=iso["pos_y"],
                            mode="markers",
                            name="Isolated / Scout",
                            marker=dict(
                                size=9,
                                color="#38bdf8",
                                line=dict(width=1.5, color="white"),
                            ),
                            hovertemplate="Isolated<br>X: %{x}, Y: %{y}<br>Conf: %{customdata:.2f}<extra></extra>",
                            customdata=iso["conf"],
                        )
                    )

                # กลุ่มพื้นที่ปะทะ (DBSCAN Clusters)
                palette = px.colors.qualitative.Set1
                for cid in sorted(
                    c for c in clustered_pts["cluster_id"].unique() if c != -1
                ):
                    sub = clustered_pts[clustered_pts["cluster_id"] == cid]
                    fig.add_trace(
                        go.Scatter(
                            x=sub["pos_x"],
                            y=sub["pos_y"],
                            mode="markers",
                            name=f"Contested Zone #{cid + 1} ({len(sub)}p)",
                            marker=dict(
                                size=12,
                                color=palette[cid % len(palette)],
                                line=dict(width=2, color="yellow"),
                            ),
                            hovertemplate=f"Cluster #{cid + 1}<br>X: %{{x}}, Y: %{{y}}<br>Conf: %{{customdata:.2f}}<extra></extra>",
                            customdata=sub["conf"],
                        )
                    )

                # Lobby Centroid
                if pd.notna(row["centroid_x"]) and pd.notna(row["centroid_y"]):
                    fig.add_trace(
                        go.Scatter(
                            x=[row["centroid_x"] * MINIMAP_W],
                            y=[row["centroid_y"] * MINIMAP_H],
                            mode="markers",
                            name="Lobby Centroid",
                            marker=dict(
                                size=16,
                                symbol="star",
                                color="#facc15",
                                line=dict(width=1.5, color="black"),
                            ),
                        )
                    )

            # Safe Zone (ถ้าเฟรมนี้ตรวจจับวงสีขาวได้)
            if pd.notna(row["zone_r"]):
                zx, zy, zr = row["zone_x"], row["zone_y"], row["zone_r"]
                fig.add_shape(
                    type="circle",
                    x0=zx - zr,
                    y0=zy - zr,
                    x1=zx + zr,
                    y1=zy + zr,
                    line=dict(color="white", width=2, dash="dash"),
                )

            fig.update_layout(
                title=f"Phase {int(row['phase_clean'])} | Match Time {row['match_time']} ({selected_ts:.0f}s)",
                legend=dict(orientation="h", yanchor="bottom", y=1.01),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_info:
            st.subheader("Frame Telemetry")
            m1, m2 = st.columns(2)
            m1.metric("Teams Alive", int(row["teams_clean"]))
            m2.metric("Players Alive", int(row["alive_clean"]))
            m3, m4 = st.columns(2)
            m3.metric("YOLO Detected", len(frame_pts))
            cov = (len(frame_pts) / max(int(row["alive_clean"]), 1)) * 100
            m4.metric("Frame Recall", f"{min(cov, 100.0):.1f}%")

            st.divider()
            st.subheader("Spatial Compression")
            s1, s2 = st.columns(2)
            s1.metric(
                "Spatial Spread",
                f"{row['spatial_spread']:.3f}"
                if pd.notna(row["spatial_spread"]) else "N/A",
            )
            s2.metric(
                "Nearest Neighbor",
                f"{row['nearest_neighbor_dist']:.3f}"
                if pd.notna(row["nearest_neighbor_dist"]) else "N/A",
            )
            st.metric("Close-Contact Pairs", int(row["close_contact_pairs"]))

            st.divider()
            st.subheader("Active Contested Zones")
            if cluster_sum.empty:
                st.info("ไม่พบกลุ่มปะทะหนาแน่นในวินาทีนี้ (ผู้เล่นกระจายตัว)")
            else:
                disp = cluster_sum.copy()
                disp["cluster_id"] = disp["cluster_id"].apply(lambda x: f"Zone #{x + 1}")
                disp["center_x"] = disp["center_x"].round(0).astype(int)
                disp["center_y"] = disp["center_y"].round(0).astype(int)
                disp["avg_conf"] = disp["avg_conf"].round(2)
                st.dataframe(disp, use_container_width=True, hide_index=True)

    # ==================== TAB 2: PHASE SPATIAL HEATMAP ====================
    with tab2:
        phases = sorted(hud_df["phase_clean"].unique().tolist())
        sel_phase = st.selectbox(
            "เลือก Phase เพื่อวิเคราะห์ Heatmap (แยกตาม Phase เพื่อป้องกันกล้องซูมคนละสเกล)",
            options=phases,
            index=0,
        )

        phase_hud = hud_df[hud_df["phase_clean"] == sel_phase]
        phase_pts = filtered_players[filtered_players["phase_clean"] == sel_phase]
        median_ts = float(phase_hud["timestamp_sec"].median())

        col_hm, col_hinfo = st.columns([2.2, 1])

        with col_hm:
            bg_img = get_minimap_frame(median_ts)
            fig_hm = go.Figure()
            add_minimap_background(fig_hm, bg_img)

            if not phase_pts.empty:
                fig_hm.add_trace(
                    go.Histogram2dContour(
                        x=phase_pts["pos_x"],
                        y=phase_pts["pos_y"],
                        colorscale="Hot",
                        reversescale=False,
                        opacity=0.60,
                        ncontours=14,
                        contours=dict(coloring="fill", showlines=False),
                        showscale=True,
                        colorbar=dict(title="Density"),
                        name="Occupancy Density",
                    )
                )

                # รัน DBSCAN ระดับ Phase (ปรับ min_samples ตามจำนวนเฟรมใน Phase)
                phase_min_samples = max(15, int(len(phase_hud) * 0.35))
                _, phase_clusters = detect_hotspots_dbscan(
                    phase_pts, eps=0.04, min_samples=phase_min_samples
                )
                if not phase_clusters.empty:
                    fig_hm.add_trace(
                        go.Scatter(
                            x=phase_clusters["center_x"],
                            y=phase_clusters["center_y"],
                            mode="markers+text",
                            text=[f"H{i + 1}" for i in range(len(phase_clusters))],
                            textposition="top center",
                            textfont=dict(color="white", size=12),
                            marker=dict(
                                size=14,
                                color="#22d3ee",
                                symbol="x",
                                line=dict(width=2, color="black"),
                            ),
                            name="Persistent Hotspots",
                        )
                    )
            else:
                phase_clusters = pd.DataFrame()

            fig_hm.update_layout(
                title=f"Phase {sel_phase} Spatial Density Heatmap ({len(phase_pts):,} detections | Ref Frame {median_ts:.0f}s)"
            )
            st.plotly_chart(fig_hm, use_container_width=True)

        with col_hinfo:
            st.subheader(f"Phase {sel_phase} Insights")
            p_row = phase_summary[phase_summary["Phase"] == sel_phase].iloc[0]
            st.metric("Phase Duration", f"{int(p_row['Duration (s)'])} s")
            st.metric(
                "Alive Drop",
                f"{int(p_row['Start Alive'])} → {int(p_row['End Alive'])}",
                f"-{int(p_row['Eliminations'])} players",
            )
            st.metric("Kill Rate", f"{p_row['Kills / Min']:.2f} kills/min")

            st.divider()
            st.subheader("Persistent Compounds (DBSCAN)")
            if not phase_pts.empty and not phase_clusters.empty:
                top_c = phase_clusters.head(8).copy()
                top_c["Hotspot"] = [f"H{i + 1}" for i in range(len(top_c))]
                top_c["Pos (X, Y)"] = top_c.apply(
                    lambda r: f"({int(r['center_x'])}, {int(r['center_y'])})", axis=1
                )
                st.dataframe(
                    top_c[["Hotspot", "points", "Pos (X, Y)"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("ไม่พบจุดยึดพื้นที่ค้างนานใน Phase นี้")

    # ==================== TAB 3: PACING & PROXIMITY ====================
    with tab3:
        st.subheader("Survival Curve & YOLO Detection Tracking")
        fig_surv = go.Figure()
        fig_surv.add_trace(
            go.Scatter(
                x=hud_df["timestamp_sec"] / 60.0,
                y=hud_df["alive_clean"],
                name="Players Alive (Cleaned HUD)",
                line=dict(color="#22c55e", width=3),
            )
        )
        fig_surv.add_trace(
            go.Scatter(
                x=hud_df["timestamp_sec"] / 60.0,
                y=hud_df["yolo_player_count"],
                name="YOLO Detected Players",
                line=dict(color="#38bdf8", width=2, dash="dot"),
            )
        )
        fig_surv.add_trace(
            go.Scatter(
                x=hud_df["timestamp_sec"] / 60.0,
                y=hud_df["teams_clean"],
                name="Teams Alive",
                line=dict(color="#f59e0b", width=2),
            )
        )
        if show_raw_hud:
            fig_surv.add_trace(
                go.Scatter(
                    x=hud_df["timestamp_sec"] / 60.0,
                    y=hud_df["alive_count"],
                    name="Alive (Raw OCR)",
                    line=dict(color="#ef4444", width=1),
                    opacity=0.6,
                )
            )
        fig_surv.update_layout(
            xaxis_title="Match Time (Minutes)",
            yaxis_title="Count",
            hovermode="x unified",
            height=400,
        )
        st.plotly_chart(fig_surv, use_container_width=True)

        st.subheader("Combat Intensity vs. Spatial Proximity")
        fig_pace = make_subplots(specs=[[{"secondary_y": True}]])
        fig_pace.add_trace(
            go.Bar(
                x=hud_df["timestamp_sec"] / 60.0,
                y=hud_df["kill_rate_per_min"],
                name="Eliminations / Min (Rolling 60s)",
                marker_color="#ef4444",
                opacity=0.55,
            ),
            secondary_y=False,
        )
        fig_pace.add_trace(
            go.Scatter(
                x=hud_df["timestamp_sec"] / 60.0,
                y=hud_df["nearest_neighbor_dist"].rolling(15, min_periods=1).mean(),
                name="Avg Nearest-Neighbor Dist (15s MA)",
                line=dict(color="#a855f7", width=2.5),
            ),
            secondary_y=True,
        )
        fig_pace.update_xaxes(title_text="Match Time (Minutes)")
        fig_pace.update_yaxes(title_text="Eliminations / Min", secondary_y=False)
        fig_pace.update_yaxes(
            title_text="Nearest-Neighbor Distance (Normalized)", secondary_y=True
        )
        fig_pace.update_layout(hovermode="x unified", height=380)
        st.plotly_chart(fig_pace, use_container_width=True)

    # ==================== TAB 4: PHASE SUMMARY & EXPORT ====================
    with tab4:
        st.subheader("Phase-by-Phase Tactical Breakdown")
        st.dataframe(phase_summary, use_container_width=True, hide_index=True)

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            fig_el = px.bar(
                phase_summary,
                x="Phase",
                y="Eliminations",
                color="Kills / Min",
                color_continuous_scale="Reds",
                title="Eliminations by Phase",
            )
            st.plotly_chart(fig_el, use_container_width=True)

        with col_b2:
            fig_rec = px.bar(
                phase_summary,
                x="Phase",
                y="Avg YOLO Recall (%)",
                color="Avg YOLO Recall (%)",
                color_continuous_scale="Blues",
                range_y=[0, 100],
                title="YOLOv8 Detection Coverage (%) by Phase",
            )
            st.plotly_chart(fig_rec, use_container_width=True)

        st.divider()
        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Download Cleaned HUD & Spatial CSV",
            hud_df.to_csv(index=False).encode("utf-8"),
            file_name="match_hud_enriched.csv",
            mime="text/csv",
        )
        d2.download_button(
            "⬇️ Download Phase Summary CSV",
            phase_summary.to_csv(index=False).encode("utf-8"),
            file_name="phase_summary.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
