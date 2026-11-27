import base64
from io import BytesIO
import os
import re

import pandas as pd
from PIL import Image
import requests
import streamlit as st

API_BASE = os.getenv("OMNIFAKE_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Omni-Fake-SET | Multimodal Forensic Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1320px; }
    .verdict-banner {
        padding: 1.15rem 1.5rem;
        border-radius: 12px;
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: 0.4px;
        margin: 0.8rem 0 1.2rem 0;
        border: 1px solid rgba(255,255,255,0.12);
    }
    .verdict-fake {
        background: linear-gradient(90deg, rgba(185, 28, 28, 0.28), rgba(127, 29, 29, 0.14));
        border-left: 6px solid #ef4444;
        color: #fecaca;
    }
    .verdict-real {
        background: linear-gradient(90deg, rgba(21, 128, 61, 0.28), rgba(20, 83, 45, 0.14));
        border-left: 6px solid #22c55e;
        color: #bbf7d0;
    }
    .verdict-uncertain {
        background: linear-gradient(90deg, rgba(180, 83, 9, 0.28), rgba(120, 53, 15, 0.14));
        border-left: 6px solid #f59e0b;
        color: #fde68a;
    }
    .badge-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(59, 130, 246, 0.18);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.35);
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def decode_b64_image(b64_str: str) -> Image.Image:
    raw = base64.b64decode(b64_str)
    return Image.open(BytesIO(raw)).convert("RGB")


def parse_specialist_scores(summary_text: str) -> dict[str, float]:
    matches = re.findall(r"([A-Za-z0-9\-\+]+)=([0-9]+(?:\.[0-9]+)?)%", summary_text or "")
    return {name: float(val) for name, val in matches}


def discover_api_endpoints() -> tuple[bool, str, str | None]:
    """Auto-discovers & caches FastAPI routes so active GPU inference never triggers a false offline alert."""
    try:
        r = requests.get(f"{API_BASE}/openapi.json", timeout=4.0)
        if r.status_code == 200:
            paths = r.json().get("paths", {})
            post_route = None
            get_hist_route = None
            for path, methods in paths.items():
                lower_p = path.lower()
                if "post" in methods and any(k in lower_p for k in ("analyze", "predict", "detect", "verify", "scan", "upload")):
                    post_route = path
                if "get" in methods and any(k in lower_p for k in ("history", "scans", "logs", "audit", "records")):
                    get_hist_route = path
            if post_route is None:
                for path, methods in paths.items():
                    if "post" in methods:
                        post_route = path
                        break
            resolved_post = post_route or "/api/analyze"
            st.session_state["cached_endpoints"] = (resolved_post, get_hist_route)
            st.session_state["api_was_online"] = True
            return True, resolved_post, get_hist_route
    except Exception:
        if "cached_endpoints" in st.session_state:
            p_route, h_route = st.session_state["cached_endpoints"]
            return True, p_route, h_route

    if st.session_state.get("api_was_online") and "cached_endpoints" in st.session_state:
        p_route, h_route = st.session_state["cached_endpoints"]
        return True, p_route, h_route

    return False, "/api/analyze", None


online, POST_ENDPOINT, HISTORY_ENDPOINT = discover_api_endpoints()

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🛡️ Omni-Fake-SET")
    st.caption("Multimodal Explainable Deepfake & Synthetic Content Verification System")

    if online:
        st.success(f"FastAPI Engine: **ONLINE** (`{POST_ENDPOINT}`)")
    else:
        st.error("FastAPI Engine: **OFFLINE** (`python -m uvicorn api:app --host 127.0.0.1 --port 8000`)")

    st.markdown("---")
    st.markdown("### 🧠 Active 4-Specialist Stack")
    st.markdown(
        """
- **Scene Spatial Forensics**  
          `DINOv2-Large + 3-Kernel SRM` *(0.9675 AUC)*
- **Face & Portrait Forensics**  
          `Multi-Face DINOv2 + SRM` *(0.9709 AUC)*
- **Inter-Frame Temporal Net**  
          `8-FPS 3D-Residual CNN` *(0.9213 AUC)*
- **Acoustic Vocoder Forensics**  
          `Multilingual XLS-R-300M + HPSS` *(0.9743 AUC)*
        """
    )

    st.markdown("---")
    st.markdown("### 📂 Supported Modalities")
    st.markdown(
        """
        <span class="badge-pill">Images (JPG/PNG/WEBP)</span>
        <span class="badge-pill">Audio (WAV/MP3/M4A)</span>
        <span class="badge-pill">Silent Video</span>
        <span class="badge-pill">Audiovisual Video</span>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    show_history = st.checkbox("Show MySQL Audit Log", value=True)


# ---------------- MAIN HEADER ----------------
st.title("🛡️ Omni-Fake-SET: Multimodal AI Forensic Verification")
st.markdown(
    "Detect **AI-generated images, diffusion videos, face-swaps, and cloned speech** with "
    "spatial Grad-CAM heatmaps, inter-frame residual analysis, and acoustic saliency attribution."
)

uploaded = st.file_uploader(
    "Upload an Image, Audio clip, or Video file for forensic inspection",
    type=["jpg", "jpeg", "png", "webp", "bmp", "wav", "mp3", "flac", "ogg", "m4a", "mp4", "avi", "mov", "mkv", "webm", "mpeg", "mpg"],
)

if uploaded is not None:
    col_preview, col_ctrl = st.columns([1.35, 1.0], gap="large")
    ext = os.path.splitext(uploaded.name)[1].lower()

    with col_preview:
        st.markdown("#### Uploaded Media Preview")
        if ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            st.image(uploaded, use_container_width=True)
        elif ext in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            st.audio(uploaded)
        else:
            st.video(uploaded)

    with col_ctrl:
        st.markdown("#### Forensic Inspection Controls")
        st.info(
            f"**File:** `{uploaded.name}`  \n"
            f"**Size:** `{uploaded.size / (1024 * 1024):.2f} MB`  \n"
            "Pipeline automatically routes to **Image**, **Audio**, **Silent Video**, or **Audiovisual 4-Specialist Fusion**."
        )
        run_btn = st.button("🔍 Run Forensic Analysis", type="primary", use_container_width=True)

    if run_btn:
        target_post = POST_ENDPOINT or "/api/analyze"
        with st.spinner("Running 4-Specialist Spatial, Temporal & Acoustic Forensics..."):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue())}
                resp = requests.post(f"{API_BASE}{target_post}", files=files, timeout=180)
                if resp.status_code != 200:
                    st.error(f"API Error ({resp.status_code}): {resp.text}")
                else:
                    st.session_state["last_result"] = resp.json()
                    st.session_state["api_was_online"] = True
            except Exception as exc:
                st.error(
                    f"Backend connection failed ({exc}). Ensure Uvicorn is running on `{API_BASE}`."
                )

# ---------------- RESULTS DISPLAY ----------------
res = st.session_state.get("last_result")
if res:
    verdict = res.get("verdict", "UNKNOWN")
    conf = res.get("confidence_pct", 0.0)
    fake_prob = res.get("fused_fake_prob", 0.0) * 100.0
    media_type = str(res.get("media_type", "")).upper()
    latency_ms = res.get("inference_time_ms", 0.0)
    scan_id = res.get("scan_id") or res.get("id") or "—"

    if "DEEPFAKE" in verdict or "SYNTHETIC" in verdict:
        banner_cls = "verdict-fake"
        icon = "🚨"
    elif "UNCERTAIN" in verdict:
        banner_cls = "verdict-uncertain"
        icon = "⚠️"
    else:
        banner_cls = "verdict-real"
        icon = "✅"

    st.markdown(
        f'<div class="verdict-banner {banner_cls}">{icon} VERDICT: {verdict} ({conf:.2f}% Confidence)</div>',
        unsafe_allow_html=True,
    )

    if res.get("uncertainty_reason"):
        st.warning(f"**Abstention / Conflict Gate Triggered:** {res['uncertainty_reason']}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fused Fake Probability", f"{fake_prob:.2f}%")
    m2.metric("Pipeline Mode", media_type)
    m3.metric("Inference Latency", f"{latency_ms:.1f} ms")
    m4.metric("MySQL Audit Scan ID", f"#{scan_id}")

    st.caption(f"**Active Execution Mode:** {res.get('mode', '')}")
    st.markdown("---")
    st.subheader("🔬 Modality Evidence & Explainability")

    vis = res.get("visual")
    aud = res.get("audio")

    if vis and aud:
        col_vis, col_aud = st.columns(2, gap="large")
    elif vis:
        col_vis, col_aud = st.container(), None
    else:
        col_vis, col_aud = None, st.container()

    if vis and col_vis is not None:
        with col_vis:
            with st.container(border=True):
                st.markdown("### 👁️ Visual & Temporal Branch (DINOv2 + SRM + 3D-Flicker)")
                st.write(vis.get("summary", ""))

                vis_specs = parse_specialist_scores(vis.get("summary", ""))
                if vis_specs:
                    st.markdown("**Specialist Breakdown (Fake Probability):**")
                    for sp_name, sp_val in vis_specs.items():
                        st.progress(min(max(sp_val / 100.0, 0.0), 1.0), text=f"{sp_name}: {sp_val:.1f}%")

                overlays = vis.get("overlays_base64") or []
                timestamps = vis.get("timestamps") or []
                weights = vis.get("frame_importance") or []

                if overlays:
                    st.markdown("**Grad-CAM Spatial Artifact Localization:**")
                    img_cols = st.columns(min(len(overlays), 4))
                    for idx, b64_img in enumerate(overlays[:4]):
                        with img_cols[idx]:
                            st.image(decode_b64_image(b64_img), use_container_width=True)
                            t_val = timestamps[idx] if idx < len(timestamps) else 0.0
                            w_val = (weights[idx] * 100.0) if idx < len(weights) else 100.0
                            st.caption(f"t={t_val:.2f}s ({w_val:.1f}%)")

    if aud and col_aud is not None:
        with col_aud:
            with st.container(border=True):
                st.markdown("### 🎙️ Acoustic Branch (Multilingual XLS-R-300M + HPSS)")
                st.write(aud.get("summary", ""))

                aud_specs = parse_specialist_scores(aud.get("summary", ""))
                if aud_specs:
                    st.markdown("**Acoustic Ensemble Breakdown (Fake Probability):**")
                    for sp_name, sp_val in aud_specs.items():
                        st.progress(min(max(sp_val / 100.0, 0.0), 1.0), text=f"{sp_name}: {sp_val:.1f}%")

                times = aud.get("timestamps") or []
                scores = aud.get("scores") or aud.get("saliency_scores") or []
                if times and scores and len(times) == len(scores):
                    st.markdown("**Temporal Acoustic Saliency Timeline:**")
                    chart_df = pd.DataFrame({"Time (s)": times, "Acoustic Saliency": scores}).set_index("Time (s)")
                    st.area_chart(chart_df, height=230, color="#38bdf8")

                peak_win = aud.get("peak_window")
                if peak_win and len(peak_win) == 2:
                    st.caption(f"Peak vocoder anomaly window isolated at **{peak_win[0]:.2f}s – {peak_win[1]:.2f}s**.")

# ---------------- MYSQL AUDIT LOG TABLE ----------------
if show_history and online and HISTORY_ENDPOINT:
    st.markdown("---")
    st.subheader("🗄️ Recent Verification Audit Log (MySQL)")
    try:
        hist_resp = requests.get(f"{API_BASE}{HISTORY_ENDPOINT}?limit=10", timeout=4)
        if hist_resp.status_code == 200:
            records = hist_resp.json()
            if isinstance(records, dict):
                for key in ("items", "scans", "history", "data", "records"):
                    if key in records and isinstance(records[key], list):
                        records = records[key]
                        break
            if isinstance(records, list) and records:
                clean_rows = [
                    {k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in row.items()}
                    if isinstance(row, dict)
                    else {"value": row}
                    for row in records
                ]
                st.dataframe(pd.DataFrame(clean_rows), use_container_width=True, hide_index=True)
            else:
                st.caption("No scans logged yet.")
    except Exception:
        st.caption("Audit log endpoint unavailable.")