import gradio as gr
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
import tempfile
import os
import json
from pathlib import Path
from datetime import datetime
from inference.pipeline import EnsembleInferencePipeline
from preprocessing.face_extraction import extract_faces_from_video, FaceExtractionConfig

pipeline = EnsembleInferencePipeline()

def format_verdict_html(label, title="Verdict"):
    if label == "REAL":
        color = "#00e676"
        glow = "0 0 28px rgba(0,230,118,0.5)"
    elif label == "FAKE":
        color = "#ff4081"
        glow = "0 0 28px rgba(255,64,129,0.5)"
    else:
        color = "var(--muted)"
        glow = "none"
        
    return f'''
    <div style="text-align:center; padding: 10px 0; display:flex; flex-direction:column; justify-content:center; height:100%;">
        <div style="font-family:'DM Mono',monospace; font-size:0.75rem; letter-spacing:0.12em; color:var(--muted); text-transform:uppercase; margin-bottom: 6px;">{title}</div>
        <div style="font-family:'Syne',sans-serif; font-size:2.4rem; font-weight:800; color:{color}; text-shadow:{glow}; letter-spacing:0.16em; transition:color 0.3s;">
            {label}
        </div>
    </div>
    '''

def format_confidence_html(text, title="Confidence"):
    parts = text.split("  ·  ")
    if len(parts) > 1:
        text_html = f"<div style='margin-bottom:8px;'>{parts[0]}</div><div style='font-size:0.85em; color:var(--muted);'>{parts[1]}</div>"
    else:
        text_html = text
        
    return f'''
    <div style="text-align:center; padding: 10px 0; display:flex; flex-direction:column; justify-content:center; height:100%;">
        <div style="font-family:'DM Mono',monospace; font-size:0.75rem; letter-spacing:0.12em; color:var(--muted); text-transform:uppercase; margin-bottom: 6px;">{title}</div>
        <div style="font-family:'DM Mono',monospace; font-size:0.95rem; color:var(--text); background:rgba(128,128,128,0.08); border:1px solid var(--border); border-radius:12px; padding: 14px; margin: 0 auto; width: 95%; transition:background 0.3s, border-color 0.3s;">
            {text_html}
        </div>
    </div>
    '''


def overlay_heatmap(heatmap: np.ndarray, original: Image.Image, alpha: float = 0.5) -> Image.Image:
    """
    Overlay a [0,1] float heatmap on top of the original image.
    """
    orig_w, orig_h = original.size
    hm = np.clip(heatmap, 0, 1)
    hm_uint8 = (hm * 255).astype(np.uint8)
    hm_resized = cv2.resize(hm_uint8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    cam_bgr = cv2.applyColorMap(hm_resized, cv2.COLORMAP_JET)
    cam_rgb = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2RGB)

    orig_np = np.array(original.convert("RGB")).astype(np.float32)
    cam_np  = cam_rgb.astype(np.float32)

    blended = (1 - alpha) * orig_np + alpha * cam_np
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    return Image.fromarray(blended)

def predict(image):
    if image is None:
        return (format_verdict_html("—", "Verdict"), format_confidence_html("Upload an image to begin", "Confidence"), None, None, None)

    result = pipeline.predict(image)

    real_prob = result["probability"] * 100
    fake_prob = (1 - result["probability"]) * 100
    label     = result["label"].upper()
    confidence_text = f"Real: {real_prob:.2f}%  |  Fake: {fake_prob:.2f}%"

    heatmaps   = result["per_model_heatmaps"]
    effnet_cam = overlay_heatmap(heatmaps["efficientnet_b3"],        image)
    vit_cam    = overlay_heatmap(heatmaps["faster_vit_2_224"],       image)
    hybrid_cam = overlay_heatmap(heatmaps["efficientformer_v2_s1"],  image)

    return (format_verdict_html(label, "Verdict"), format_confidence_html(confidence_text, "Confidence"), effnet_cam, vit_cam, hybrid_cam)

# ── Badge overlay helper ────────────────────────────────────────────────────────
def _stamp_badge(pil_img: Image.Image, label: str, real_pct: float, fake_pct: float) -> Image.Image:
    """
    Draw a small verdict badge in the top-left corner of a PIL image.
    Green border = REAL, red border = FAKE.
    """
    img = pil_img.convert("RGBA").copy()
    draw = ImageDraw.Draw(img, "RGBA")
    W, H = img.size

    # Border colour
    border_color = (0, 230, 118, 220) if label == "REAL" else (255, 64, 129, 220)
    draw.rectangle([0, 0, W - 1, H - 1], outline=border_color, width=4)

    # Badge background
    pad = 6
    text = f"{label}  R:{real_pct:.0f}% F:{fake_pct:.0f}%"
    font = ImageFont.load_default()
    bbox = draw.textbbox((pad, pad), text, font=font)
    bx1, by1, bx2, by2 = bbox
    draw.rectangle([bx1 - 4, by1 - 3, bx2 + 4, by2 + 3], fill=(10, 12, 18, 200))
    draw.text((pad, pad), text, font=font, fill=border_color)

    return img.convert("RGB")

# ── Video analysis function ─────────────────────────────────────────────────────
def predict_video(video_path, sample_fps: float = 1.0, max_frames: int = 30,
                  progress=gr.Progress(track_tqdm=False)):
    if video_path is None:
        return (format_verdict_html("—", "Video Verdict"), format_confidence_html("Upload a video to begin", "Aggregated Confidence"), [], "No video analysed yet.")

    print(f"[predict_video] Received video_path: {video_path}")
    progress(0.0, desc="Setting up face extractor …")

    tmp_dir = Path(tempfile.mkdtemp(prefix="df_video_"))
    config = FaceExtractionConfig(
        output_dir=tmp_dir,
        sample_fps=sample_fps,
        margin=0.30,
        min_face_size=60,
        image_size=224,
        save_format="png",
    )

    try:
        progress(0.05, desc="Extracting faces from video …")
        face_paths = extract_faces_from_video(video_path, config)
    except Exception as e:
        return (format_verdict_html("ERROR", "Video Verdict"), format_confidence_html(f"Face extraction failed: {e}", "Aggregated Confidence"), [], f"Error: {e}")

    if not face_paths:
        return (
            format_verdict_html("NO FACE FOUND", "Video Verdict"),
            format_confidence_html("Could not detect any faces in the video.", "Aggregated Confidence"),
            [],
            "No faces detected — try a video with a clearly visible face.",
        )

    face_paths = face_paths[:max_frames]
    n = len(face_paths)

    progress(0.15, desc=f"Analysing {n} frame(s) …")

    frame_results = []
    gallery_items  = []

    for i, fp in enumerate(face_paths):
        frac = 0.15 + 0.80 * (i / n)
        progress(frac, desc=f"Frame {i + 1}/{n} — ensemble inference …")

        try:
            face_img = Image.open(fp).convert("RGB")
            result   = pipeline.predict(face_img)
        except Exception as e:
            continue

        real_pct = result["probability"] * 100
        fake_pct = (1 - result["probability"]) * 100
        label    = result["label"].upper()

        badged = _stamp_badge(face_img, label, real_pct, fake_pct)

        gallery_items.append(
            (badged, f"Frame {i + 1} | {label} | R:{real_pct:.1f}% F:{fake_pct:.1f}%")
        )

        frame_results.append({
            "frame": i + 1,
            "label": label,
            "real_pct": round(real_pct, 2),
            "fake_pct": round(fake_pct, 2),
        })

    progress(0.97, desc="Aggregating results …")

    if not frame_results:
        return (format_verdict_html("ERROR", "Video Verdict"), format_confidence_html("All frames failed inference.", "Aggregated Confidence"), [], "Inference error on every frame.")

    all_real_probs = [r["real_pct"] / 100 for r in frame_results]
    mean_real = float(np.mean(all_real_probs))
    mean_fake = 1 - mean_real

    n_real = sum(1 for r in frame_results if r["label"] == "REAL")
    n_fake = len(frame_results) - n_real

    # Verdict: FAKE if the mean probability across all frames leans FAKE,
    # OR if at least half of the frames are individually classified as FAKE.
    fake_ratio = n_fake / len(frame_results)
    if mean_fake > 0.50 or fake_ratio >= 0.50:
        video_label = "FAKE"
    else:
        video_label = "REAL"

    confidence_text = (
        f"Real: {mean_real * 100:.2f}%  |  Fake: {mean_fake * 100:.2f}%  "
        f"·  {n_real}/{len(frame_results)} frames REAL  |  {n_fake}/{len(frame_results)} frames FAKE"
    )

    summary = {
        "analysed_at": datetime.now().isoformat(timespec="seconds"),
        "total_frames_analysed": len(frame_results),
        "video_verdict": video_label,
        "mean_real_probability": round(mean_real, 4),
        "mean_fake_probability": round(mean_fake, 4),
        "frames_real": n_real,
        "frames_fake": n_fake,
        "per_frame": frame_results,
    }
    summary_md = (
        f"**Video Verdict: {video_label}**\n\n"
        f"- Frames analysed: **{len(frame_results)}**\n"
        f"- Mean Real prob: **{mean_real * 100:.2f}%**\n"
        f"- Mean Fake prob: **{mean_fake * 100:.2f}%**\n"
        f"- Frames REAL: **{n_real}** | Frames FAKE: **{n_fake}**\n"
        f"```json\n{json.dumps(summary, indent=2)}\n```"
    )

    progress(1.0, desc="Done!")
    return (format_verdict_html(video_label, "Video Verdict"), format_confidence_html(confidence_text, "Aggregated Confidence"), gallery_items, summary_md)


# ── Custom CSS ─────────────────────────────────────────────────────────────────
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&display=swap');

/* ─── THEME TOKENS ─────────────────────────────────────────── */
:root {
    --bg:       #080b12;
    --surface:  #0e1117;
    --border:   #1a2035;
    --accent:   #00e5ff;
    --accent2:  #ff4081;
    --accent3:  #7c4dff;
    --text:     #e8eaf6;
    --muted:    #5a6a90;
    --radius:   16px;
    --card-bg:  rgba(14,17,23,.85);
    --shadow:   0 8px 40px rgba(0,0,0,.5);
    --t: .3s cubic-bezier(.4,0,.2,1);
}
html[data-theme="light"] {
    --bg:       #f0f3ff;
    --surface:  #ffffff;
    --border:   #ccd1e8;
    --accent:   #0070f3;
    --accent2:  #e91e63;
    --accent3:  #6200ea;
    --text:     #111827;
    --muted:    #6b7a9f;
    --card-bg:  rgba(255,255,255,.92);
    --shadow:   0 8px 32px rgba(140,155,210,.18);
}

/* ─── GLOBAL RESET / TRANSITIONS ───────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }
body, .gradio-container {
    transition: background-color var(--t), color var(--t) !important;
    background: var(--bg) !important;
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
    min-height: 100vh;
}

/* ─── ALL INPUT / TEXTAREA / BLOCK ELEMENTS (light fix) ─────── */
input, textarea, select,
.gradio-textbox textarea, .gradio-textbox input,
.block, .form, .box,
.wrap, .gap, .panel,
.gradio-container .block,
.svelte-1gfkn6j,
.prose, .markdown {
    transition: background-color var(--t), color var(--t), border-color var(--t) !important;
}
html[data-theme="light"] input,
html[data-theme="light"] textarea,
html[data-theme="light"] select {
    background: #fff !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
}
html[data-theme="light"] .block,
html[data-theme="light"] .form,
html[data-theme="light"] .wrap,
html[data-theme="light"] .gradio-container .block {
    background: transparent !important;
    color: var(--text) !important;
}
html[data-theme="light"] label,
html[data-theme="light"] label span,
html[data-theme="light"] .label-wrap span,
html[data-theme="light"] p {
    color: var(--muted) !important;
}

/* Fix for Gradio image labels and icon buttons in light mode */
html[data-theme="light"] .label-wrap, 
html[data-theme="light"] .icon-button,
html[data-theme="light"] button.icon-button {
    background: rgba(255, 255, 255, 0.8) !important;
    color: var(--text) !important;
}
html[data-theme="light"] .label-wrap {
    border-color: var(--border) !important;
}

/* ─── ANIMATED BACKGROUND ORBS ─────────────────────────────── */
@keyframes orb1 {
    0%,100% { transform: translate(0,0) scale(1); }
    50%      { transform: translate(40px,-25px) scale(1.1); }
}
.gradio-container::before {
    content: '';
    position: fixed; inset: 0;
    background:
        radial-gradient(ellipse 60% 50% at 15% 10%, rgba(0,229,255,.11) 0%, transparent 55%),
        radial-gradient(ellipse 55% 60% at 85% 85%, rgba(255,64,129,.08) 0%, transparent 55%),
        radial-gradient(ellipse 40% 40% at 50% 50%, rgba(124,77,255,.05) 0%, transparent 60%);
    pointer-events: none; z-index: 0;
    animation: orb1 18s ease-in-out infinite;
}
html[data-theme="light"] .gradio-container::before {
    background:
        radial-gradient(ellipse 60% 50% at 15% 10%, rgba(0,112,243,.07) 0%, transparent 55%),
        radial-gradient(ellipse 55% 60% at 85% 85%, rgba(233,30,99,.05) 0%, transparent 55%);
}

/* ─── HEADER ────────────────────────────────────────────────── */
.df-header { text-align:center; padding:2rem 1rem 1.5rem; position:relative; }
.df-title-small {
    font-family:'DM Mono',monospace; font-size:.65rem;
    letter-spacing:.26em; text-transform:uppercase;
    color:var(--muted); margin:0 0 .5rem;
}
@keyframes shimmer {
    0%  { background-position: -300% center; }
    100%{ background-position:  300% center; }
}
.df-header h1 {
    font-size: clamp(1.5rem,4vw,2.6rem);
    font-weight: 800; letter-spacing: -0.03em;
    background: linear-gradient(120deg,
        var(--accent) 0%, var(--accent3) 35%,
        var(--accent2) 65%, var(--accent) 100%);
    background-size: 300% auto;
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmer 5s linear infinite;
    margin: 0 0 .5rem;
}
.df-header p { color:var(--muted); font-size:.82rem; font-family:'DM Mono',monospace; letter-spacing:.06em; margin:0; }

/* ─── BADGE PILLS ───────────────────────────────────────────── */
@keyframes bpulse {
    0%,100%{ opacity:1; transform:scale(1); }
    50%    { opacity:.7; transform:scale(.96); }
}
.df-badge { display:inline-flex; gap:8px; margin-top:1rem; flex-wrap:wrap; justify-content:center; }
.df-badge span {
    background:rgba(255,255,255,.05);
    border:1px solid var(--border); border-radius:999px;
    padding:4px 15px; font-size:.68rem;
    font-family:'DM Mono',monospace; color:var(--accent); letter-spacing:.06em;
    animation:bpulse 3.5s ease-in-out infinite;
    transition: border-color var(--t), background var(--t);
}
.df-badge span:nth-child(2){ animation-delay:.6s;  color:var(--accent3); }
.df-badge span:nth-child(3){ animation-delay:1.2s; color:var(--accent2); }
.df-badge span:nth-child(4){ animation-delay:1.8s; color:var(--accent); }
.df-badge span:nth-child(5){ animation-delay:2.4s; color:var(--accent3); }
html[data-theme="light"] .df-badge span { background:rgba(0,0,0,.04); }

/* ─── THEME TOGGLE PILL ─────────────────────────────────────── */
#df-theme-toggle { position:fixed; top:16px; right:20px; z-index:9999; }
#theme-btn {
    display:flex; align-items:center; gap:8px;
    padding:8px 16px; border-radius:999px;
    border:1.5px solid var(--border);
    background:var(--surface); color:var(--text);
    font-family:'DM Mono',monospace; font-size:.72rem;
    letter-spacing:.06em; cursor:pointer;
    box-shadow:0 2px 16px rgba(0,0,0,.22);
    transition: all var(--t);
}
#theme-btn:hover {
    border-color:var(--accent);
    box-shadow:0 0 0 3px color-mix(in srgb, var(--accent) 18%, transparent);
    transform:translateY(-1px);
}
#toggle-track {
    width:32px; height:18px; border-radius:999px;
    background:var(--border); position:relative;
    transition:background var(--t); flex-shrink:0;
}
#toggle-track.lit { background:var(--accent); }
#toggle-thumb {
    position:absolute; top:2px; left:2px;
    width:14px; height:14px; border-radius:50%;
    background:#fff; box-shadow:0 1px 4px rgba(0,0,0,.3);
    transition:transform var(--t);
}
#toggle-track.lit #toggle-thumb { transform:translateX(14px); }

/* ─── PANEL CARDS (glassmorphism) ───────────────────────────── */
.panel-card {
    background: var(--card-bg) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    overflow: hidden;
    box-shadow: var(--shadow) !important;
    transition: border-color var(--t), box-shadow var(--t) !important;
}
.panel-card:hover {
    border-color: rgba(0,229,255,.3) !important;
    box-shadow: var(--shadow), 0 0 0 1px rgba(0,229,255,.1) !important;
}
html[data-theme="light"] .panel-card {
    background: rgba(255,255,255,.92) !important;
}
html[data-theme="light"] .panel-card:hover {
    border-color: rgba(0,112,243,.3) !important;
    box-shadow: var(--shadow), 0 0 0 1px rgba(0,112,243,.1) !important;
}

/* ─── UPLOAD ZONE (scan-line) ────────────────────────────────── */
@keyframes scanline {
    0%  { top:0%;   opacity:0; }
    6%  { opacity:1; }
    94% { opacity:1; }
    100%{ top:100%; opacity:0; }
}
.upload-zone { position:relative; overflow:hidden; }
.upload-zone::after {
    content:''; position:absolute; left:0; right:0;
    height:2px; top:0;
    background:linear-gradient(90deg, transparent, var(--accent), transparent);
    animation:scanline 4s ease-in-out infinite;
    pointer-events:none; z-index:10;
}
.upload-zone .wrap {
    border:2px dashed var(--border) !important;
    border-radius:var(--radius) !important;
    background:rgba(255,255,255,.015) !important;
    min-height:260px;
    transition: border-color var(--t), background var(--t) !important;
}
.upload-zone .wrap:hover {
    border-color:var(--accent) !important;
    background:rgba(0,229,255,.04) !important;
}
html[data-theme="light"] .upload-zone .wrap {
    background:rgba(0,0,0,.025) !important;
}
html[data-theme="light"] .upload-zone .wrap:hover {
    background:rgba(0,112,243,.05) !important;
}

/* ─── BUTTONS ───────────────────────────────────────────────── */
#submit-btn {
    background:linear-gradient(135deg,var(--accent) 0%,var(--accent3) 100%) !important;
    border:none !important; border-radius:12px !important;
    color:#fff !important; font-family:'Syne',sans-serif !important;
    font-weight:700 !important; font-size:1rem !important;
    letter-spacing:.06em !important; padding:14px 0 !important;
    width:100% !important; cursor:pointer;
    box-shadow:0 0 32px rgba(0,229,255,.3) !important;
    transition: opacity var(--t), transform var(--t), box-shadow var(--t) !important;
}
#submit-btn:hover  { opacity:.9; transform:translateY(-2px); box-shadow:0 10px 36px rgba(0,229,255,.5) !important; }
#submit-btn:active { transform:translateY(0); }

#clear-btn {
    background:transparent !important;
    border:1px solid var(--border) !important; border-radius:12px !important;
    color:var(--muted) !important; font-family:'Syne',sans-serif !important;
    font-weight:600 !important; font-size:.95rem !important;
    padding:14px 0 !important; width:100% !important; cursor:pointer;
    transition: border-color var(--t), color var(--t) !important;
}
#clear-btn:hover { border-color:var(--accent2) !important; color:var(--accent2) !important; }

/* ─── SECTION LABEL / DIVIDER / HEATMAPS ───────────────────── */
.section-label {
    font-size:.66rem; font-family:'DM Mono',monospace;
    letter-spacing:.16em; color:var(--muted);
    text-transform:uppercase;
}
.heatmap-img img { border-radius:12px; border:1px solid var(--border); width:100%; object-fit:cover; }
.df-divider {
    border:none; border-top:1px solid var(--border); margin:1.5rem 0;
    transition: border-color var(--t);
}
label span, .label-wrap span {
    font-family:'DM Mono',monospace !important; font-size:.68rem !important;
    letter-spacing:.1em !important; color:var(--muted) !important;
    text-transform:uppercase !important;
}

/* ─── SCROLLBAR ─────────────────────────────────────────────── */
footer { display:none !important; }
::-webkit-scrollbar { width:5px; }
::-webkit-scrollbar-track { background:var(--bg); }
::-webkit-scrollbar-thumb { background:var(--border); border-radius:3px; }

/* ─── TABS ──────────────────────────────────────────────────── */
#main-tabs .tab-nav button {
    font-family:'DM Mono',monospace !important; font-size:.76rem !important;
    letter-spacing:.1em !important; color:var(--muted) !important;
    background:transparent !important; border-bottom:2px solid transparent !important;
    padding:10px 24px !important;
    transition: color var(--t), border-color var(--t) !important;
}
#main-tabs .tab-nav button.selected { color:var(--accent) !important; border-bottom-color:var(--accent) !important; }
#main-tabs .tab-nav button:hover:not(.selected) { color:var(--text) !important; }

/* ─── VIDEO UPLOAD ZONE ─────────────────────────────────────── */
#video-upload .wrap {
    border:2px dashed var(--border) !important; border-radius:var(--radius) !important;
    background:rgba(255,255,255,.015) !important; min-height:240px;
    transition: border-color var(--t), background var(--t) !important;
}
#video-upload .wrap:hover {
    border-color:var(--accent2) !important;
    background:rgba(255,64,129,.04) !important;
}
html[data-theme="light"] #video-upload .wrap { background:rgba(0,0,0,.025) !important; }
html[data-theme="light"] #video-upload .wrap:hover { background:rgba(233,30,99,.04) !important; }

#vid-submit-btn {
    background:linear-gradient(135deg,var(--accent2) 0%,var(--accent3) 100%) !important;
    border:none !important; border-radius:12px !important;
    color:#fff !important; font-family:'Syne',sans-serif !important;
    font-weight:700 !important; font-size:1rem !important; letter-spacing:.06em !important;
    padding:14px 0 !important; width:100% !important; cursor:pointer;
    box-shadow:0 0 28px rgba(255,64,129,.28) !important;
    transition: opacity var(--t), transform var(--t) !important;
}
#vid-submit-btn:hover  { opacity:.9; transform:translateY(-2px); }
#vid-submit-btn:active { transform:translateY(0); }

#vid-clear-btn {
    background:transparent !important; border:1px solid var(--border) !important;
    border-radius:12px !important; color:var(--muted) !important;
    font-family:'Syne',sans-serif !important; font-weight:600 !important;
    font-size:.95rem !important; padding:14px 0 !important; width:100% !important;
    cursor:pointer;
    transition: border-color var(--t), color var(--t) !important;
}
#vid-clear-btn:hover { border-color:var(--accent) !important; color:var(--accent) !important; }

#vid-label-box textarea, #vid-label-box input {
    font-family:'Syne',sans-serif !important; font-size:1.9rem !important;
    font-weight:800 !important; text-align:center !important;
    color:var(--accent2) !important; background:transparent !important;
    border:none !important; letter-spacing:.16em !important;
}
#vid-confidence-box textarea, #vid-confidence-box input {
    font-family:'DM Mono',monospace !important; font-size:.82rem !important;
    text-align:center !important; color:var(--text) !important;
    background:rgba(255,255,255,.04) !important;
    border:1px solid var(--border) !important; border-radius:10px !important;
    transition: background var(--t), border-color var(--t), color var(--t) !important;
}
html[data-theme="light"] #vid-confidence-box textarea,
html[data-theme="light"] #vid-confidence-box input {
    background: rgba(0,0,0,.04) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
}

/* ─── SLIDERS (light mode fix) ───────────────────────────────── */
#fps-slider input[type=range], #maxframes-slider input[type=range] {
    accent-color:var(--accent) !important;
}
html[data-theme="light"] .gradio-slider .wrap,
html[data-theme="light"] #fps-slider,
html[data-theme="light"] #maxframes-slider {
    background: transparent !important;
    color: var(--text) !important;
}
html[data-theme="light"] #fps-slider span,
html[data-theme="light"] #maxframes-slider span {
    color: var(--text) !important;
}

/* ─── GALLERY ───────────────────────────────────────────────── */
#frame-gallery .grid-wrap { gap:6px !important; }
#frame-gallery img {
    border-radius:10px; border:1px solid var(--border);
    transition: border-color var(--t), transform var(--t);
}
#frame-gallery img:hover { border-color:var(--accent2) !important; transform:scale(1.05); }

/* ─── ACCORDION ─────────────────────────────────────────────── */
#summary-accordion {
    background:var(--surface) !important;
    border:1px solid var(--border) !important; border-radius:var(--radius) !important;
    margin-top:1rem;
    transition: background var(--t), border-color var(--t) !important;
}
html[data-theme="light"] #summary-accordion {
    background: #fff !important;
}

/* ─── CREATIVE LOADING / ANALYSIS ANIMATION ─────────────────── */
.pending, .generating {
    position: relative;
    overflow: hidden;
}
.pending::before, .generating::before {
    content: "";
    position: absolute;
    top: 0; left: -100%; width: 50%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(0, 229, 255, 0.4), transparent);
    animation: scan-loading 1.5s ease-in-out infinite;
    z-index: 99;
    pointer-events: none;
}
@keyframes scan-loading {
    0% { left: -100%; }
    100% { left: 200%; }
}
.generating {
    animation: pulse-glow 2s infinite !important;
}
@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 15px rgba(0, 229, 255, 0.2); border-color: rgba(0, 229, 255, 0.4); }
    50% { box-shadow: 0 0 30px rgba(0, 229, 255, 0.6); border-color: rgba(0, 229, 255, 0.8); }
}
html[data-theme="light"] .pending::before, html[data-theme="light"] .generating::before {
    background: linear-gradient(90deg, transparent, rgba(0, 112, 243, 0.3), transparent);
}
"""

custom_head = """
<script>
    /* ── Theme toggle ───────────────────────────────────────────── */
    window.dfToggleTheme = function() {
        const html  = document.documentElement;
        const isLight = html.getAttribute('data-theme') === 'light';
        html.setAttribute('data-theme', isLight ? 'dark' : 'light');
        
        var icon = document.getElementById('theme-icon');
        var label = document.getElementById('theme-label');
        var track = document.getElementById('toggle-track');
        
        if (icon) icon.textContent  = isLight ? '🌙' : '☀️';
        if (label) label.textContent = isLight ? 'Dark' : 'Light';
        if (track) {
            isLight ? track.classList.remove('lit') : track.classList.add('lit');
        }
        localStorage.setItem('df-theme', isLight ? 'dark' : 'light');
    };

    /* Restore on load & setup observer */
    document.addEventListener("DOMContentLoaded", function() {
        const saved = localStorage.getItem('df-theme');
        if (saved === 'light') {
            document.documentElement.setAttribute('data-theme', 'light');
            setTimeout(function() {
                var icon = document.getElementById('theme-icon');
                var label = document.getElementById('theme-label');
                var track = document.getElementById('toggle-track');
                if(icon) icon.textContent  = '☀️';
                if(label) label.textContent = 'Light';
                if(track) track.classList.add('lit');
            }, 300);
        }

        
    });
</script>
"""

# ── Build UI ───────────────────────────────────────────────────────────────────
with gr.Blocks() as demo:

    gr.HTML("""
    <!-- ── Theme toggle pill ── -->
    <div id="df-theme-toggle">
      <button id="theme-btn" onclick="dfToggleTheme()">
        <span id="theme-icon">🌙</span>
        <div id="toggle-track"><div id="toggle-thumb"></div></div>
        <span id="theme-label">Dark</span>
      </button>
    </div>

    <!-- ── Header ── -->
    <div class="df-header">
        <p class="df-title-small">Deepfake Detection System</p>
        <h1>Detection Engine</h1>
        <p>CNN &middot; Vision Transformer &middot; Hybrid Ensemble</p>
        <div class="df-badge">
            <span>EfficientNet-B3</span>
            <span>FasterViT-2-224</span>
            <span>EfficientFormer-V2</span>
            <span>Grad-CAM</span>
            <span>Video Analysis</span>
        </div>
    </div>
    """)

    with gr.Tabs(elem_id="main-tabs"):

        # ════════════════════════════════════════════════════════════════════
        # TAB 1 — IMAGE
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("🖼  Image", elem_id="tab-image"):

            with gr.Row(equal_height=False):

                # ── LEFT: upload ──────────────────────────────────────────────
                with gr.Column(scale=5, elem_classes="panel-card"):
                    image_input = gr.Image(
                        type="pil",
                        label="Upload Image",
                        elem_classes="upload-zone",
                        sources=["upload", "webcam", "clipboard"],
                        height=300,
                        show_label=False,
                    )
                    with gr.Row():
                        clear_btn  = gr.Button("✕  Clear", elem_id="clear-btn")
                        submit_btn = gr.Button("Analyse →", elem_id="submit-btn", variant="primary")

                # ── RIGHT: results ────────────────────────────────────────────
                with gr.Column(scale=7, elem_classes="panel-card"):
                    with gr.Row():
                        label_out = gr.HTML(
                            value=format_verdict_html("—", "Verdict"),
                            elem_id="label-box",
                            scale=4,
                        )
                        conf_out = gr.HTML(
                            value=format_confidence_html("Upload an image to begin", "Confidence"),
                            elem_id="confidence-box",
                            scale=6,
                        )

            # ── HEATMAPS ──────────────────────────────────────────────────────
            gr.HTML("""
                <hr class="df-divider">
                <p class="section-label" style="text-align:center;padding:0 1rem 0.6rem">
                    Grad-CAM Activation Maps &nbsp;·&nbsp; heatmap overlaid on source image
                </p>
            """)

            with gr.Row():
                with gr.Column(elem_classes="panel-card heatmap-img"):
                    effnet_out = gr.Image(label="EfficientNet · CNN",       interactive=False)
                with gr.Column(elem_classes="panel-card heatmap-img"):
                    vit_out    = gr.Image(label="FasterViT · Transformer",  interactive=False)
                with gr.Column(elem_classes="panel-card heatmap-img"):
                    hybrid_out = gr.Image(label="EfficientFormer · Hybrid", interactive=False)

            # ── Wire image tab ────────────────────────────────────────────────
            img_outputs = [label_out, conf_out, effnet_out, vit_out, hybrid_out]
            submit_btn.click(fn=predict, inputs=image_input, outputs=img_outputs)
            
            def reset_image_ui():
                return [None, format_verdict_html("—", "Verdict"), format_confidence_html("Upload an image to begin", "Confidence"), None, None, None]
            
            clear_btn.click(fn=reset_image_ui, inputs=[], outputs=[image_input] + img_outputs)

        # ════════════════════════════════════════════════════════════════════
        # TAB 2 — VIDEO
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("🎬  Video", elem_id="tab-video"):

            gr.HTML("""
            <div style="text-align:center;padding:.6rem 1rem 1rem;font-family:'DM Mono',monospace;
                        font-size:.72rem;letter-spacing:.06em;color:#6c7a9c;">
                Upload an MP4/MOV/AVI · Faces are extracted per sampled frame · Ensemble runs on each crop
            </div>
            """)

            with gr.Row(equal_height=False):

                # ── LEFT: video upload + controls ─────────────────────────────
                with gr.Column(scale=4, elem_classes="panel-card"):
                    video_input = gr.File(
                        label="Upload Video",
                        elem_id="video-upload",
                        file_types=["video"],
                        height=260,
                        show_label=False,
                    )
                    fps_slider = gr.Slider(
                        minimum=0.25,
                        maximum=5.0,
                        value=1.0,
                        step=0.25,
                        label="Sample rate (frames/sec)",
                        elem_id="fps-slider",
                        info="Higher = more frames analysed (slower)",
                    )
                    max_frames_slider = gr.Slider(
                        minimum=5,
                        maximum=60,
                        value=20,
                        step=5,
                        label="Max frames to analyse",
                        elem_id="maxframes-slider",
                        info="Cap to keep inference time reasonable",
                    )
                    with gr.Row():
                        vid_clear_btn  = gr.Button("✕  Clear", elem_id="vid-clear-btn")
                        vid_submit_btn = gr.Button("Analyse Video →", elem_id="vid-submit-btn", variant="primary")

                # ── RIGHT: video verdict ───────────────────────────────────────
                with gr.Column(scale=8, elem_classes="panel-card"):
                    with gr.Row():
                        vid_label_out = gr.HTML(
                            value=format_verdict_html("—", "Video Verdict"),
                            elem_id="vid-label-box",
                            scale=3,
                        )
                        vid_conf_out = gr.HTML(
                            value=format_confidence_html("Upload a video to begin", "Aggregated Confidence"),
                            elem_id="vid-confidence-box",
                            scale=7,
                        )

            # ── Frame gallery ─────────────────────────────────────────────────
            gr.HTML("""
                <hr class="df-divider">
                <p class="section-label" style="text-align:center;padding:0 1rem 0.6rem">
                    Per-Frame Results &nbsp;·&nbsp; each thumbnail shows the face crop with verdict badge
                </p>
            """)

            vid_gallery = gr.Gallery(
                label="Frame-by-Frame Analysis",
                elem_id="frame-gallery",
                columns=6,
                rows=3,
                height=340,
                object_fit="cover",
                show_label=False,
            )

            # ── JSON / Summary accordion ───────────────────────────────────────
            with gr.Accordion("📋  Full JSON Summary", open=False, elem_id="summary-accordion"):
                vid_summary_out = gr.Markdown(
                    value="_Run analysis to see the full report._",
                    elem_id="summary-md",
                )

            # ── Wire video tab ────────────────────────────────────────────────
            vid_outputs = [vid_label_out, vid_conf_out, vid_gallery, vid_summary_out]

            vid_submit_btn.click(
                fn=predict_video,
                inputs=[video_input, fps_slider, max_frames_slider],
                outputs=vid_outputs,
            )
            
            def reset_video_ui():
                return [None, format_verdict_html("—", "Video Verdict"), format_confidence_html("Upload a video to begin", "Aggregated Confidence"), None, "_Run analysis to see the full report._"]
            
            vid_clear_btn.click(fn=reset_video_ui, inputs=[], outputs=[video_input] + vid_outputs)

    # ── Footer ────────────────────────────────────────────────────────────────
    gr.HTML("""
    <div style="text-align:center;padding:1.5rem 0 .5rem;font-family:'DM Mono',monospace;
                font-size:.65rem;letter-spacing:.12em;color:#2a3450;">
        DEEPFAKE DETECTION SYSTEM · CNN + ViT + HYBRID ENSEMBLE · IMAGE &amp; VIDEO
    </div>
    """)

if __name__ == "__main__":
    demo.launch(css=custom_css, head=custom_head, theme=gr.themes.Base(), server_name="127.0.0.1")
