r"""
Web Demo Streamlit — Hệ thống phát hiện hành vi bạo lực trên camera giám sát (CCTV)
Hỗ trợ 2 mô hình đã huấn luyện trên cùng bộ dữ liệu dataset_v10_cross_scene:
  - RT-DETR-l v10 (mô hình chính — chính xác & tổng quát nhất)
  - YOLO11n v10   (mô hình siêu nhẹ — tốc độ cao ~69 FPS)

Chạy ứng dụng:
    .\.venv\Scripts\streamlit.exe run d:\CV\app_demo.py
Hoặc bấm đúp: d:\CV\Mo_web_demo.cmd
"""
from collections import deque
import json
from pathlib import Path
import subprocess
import tempfile
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st
import torch
from ultralytics import RTDETR, YOLO

ROOT = Path(__file__).resolve().parent

MODEL_REGISTRY = {
    "RT-DETR-l v10 (Khuyên dùng — Chính xác nhất)": {
        "key": "rtdetr",
        "cls": RTDETR,
        "weights": ROOT / "ket_qua_rtdetr_l_v10_adamw" / "weights" / "best.pt",
        "default_conf": 0.40,
        "desc": "Vision Transformer (~63 MB) | Valid mAP@50-95: 55,82% | Test F1 khung: 80,69% | ~17 FPS",
    },
    "YOLO11n v10 (Siêu nhẹ — Tốc độ cao)": {
        "key": "yolo11n",
        "cls": YOLO,
        "weights": ROOT / "ket_qua_yolo11n_v10_adamw" / "weights" / "best.pt",
        "default_conf": 0.35,
        "desc": "CNN Nano (~5,2 MB) | Valid mAP@50: 78,08% | Test F1 khung: 71,63% | ~69 FPS",
    },
}


st.set_page_config(
    page_title="Demo Phát Hiện Bạo Lực CCTV — RT-DETR-l & YOLO11n",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .alert-box-danger {
        padding: 14px 18px; border-radius: 10px;
        background: #fee2e2; border-left: 6px solid #dc2626;
        color: #7f1d1d; font-weight: 600; font-size: 16px; margin: 10px 0;
    }
    .alert-box-safe {
        padding: 14px 18px; border-radius: 10px;
        background: #dcfce7; border-left: 6px solid #16a34a;
        color: #14532d; font-weight: 600; font-size: 16px; margin: 10px 0;
    }
    .model-caption {
        font-size: 13px; color: #475569; background: #f1f5f9;
        padding: 8px 12px; border-radius: 8px; margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp trọng số mô hình lên GPU...")
def load_model(model_name: str):
    cfg = MODEL_REGISTRY[model_name]
    wpath = cfg["weights"]
    if not wpath.is_file():
        raise FileNotFoundError(f"Không tìm thấy trọng số: {wpath}")
    return cfg["cls"](str(wpath))


def get_device():
    return 0 if torch.cuda.is_available() else "cpu"


def run_single_image(model, bgr_img: np.ndarray, conf: float):
    device = get_device()
    t0 = time.perf_counter()
    res = model.predict(bgr_img, imgsz=640, conf=conf, device=device, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000.0
    boxes = []
    confs = []
    if res.boxes is not None and len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy().tolist()
        confs = res.boxes.conf.cpu().numpy().tolist()
    return boxes, confs, ms


def draw_boxes_bgr(
    bgr_img: np.ndarray,
    boxes,
    confs,
    alert_active=None,
    hits_text: str = "",
    fps_val: float = 0.0,
):
    vis = bgr_img.copy()
    h, w = vis.shape[:2]
    thick = max(2, int(round(min(h, w) / 260)))
    font_scale = max(0.55, min(h, w) / 900.0)

    for box, score in zip(boxes, confs):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = (0, 0, 235) if (alert_active is None or alert_active) else (0, 140, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        label = f"fight {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(vis, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 4, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if alert_active is not None:
        bar_h = max(36, int(h * 0.075))
        overlay = vis.copy()
        bar_col = (20, 20, 210) if alert_active else (30, 130, 45)
        cv2.rectangle(overlay, (0, 0), (w, bar_h), bar_col, -1)
        vis = cv2.addWeighted(overlay, 0.72, vis, 0.28, 0)
        status_txt = "ALERT: FIGHT DETECTED" if alert_active else "STATUS: NORMAL"
        info_txt = f"{status_txt} | {hits_text} | {fps_val:.1f} FPS"
        cv2.putText(
            vis,
            info_txt,
            (12, int(bar_h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.55, bar_h / 58.0),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return vis


def transcode_to_h264(src_mp4: Path, dst_mp4: Path) -> Path:
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(src_mp4),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        if proc.returncode == 0 and dst_mp4.is_file() and dst_mp4.stat().st_size > 1024:
            return dst_mp4
    except Exception:
        pass
    return src_mp4


def collect_sample_videos():
    samples = {}
    ext_dir = ROOT / "ext_test_videos"
    if ext_dir.is_dir():
        for p in sorted(ext_dir.iterdir()):
            if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"):
                samples[f"[CCTV ngoài] {p.name}"] = p
    vid_dir = ROOT / "vid"
    if vid_dir.is_dir():
        # Chỉ ưu tiên bối cảnh 3 (chưa từng học trong Train)
        for p in sorted(vid_dir.glob("*_3_*.mp4")):
            samples[f"[Bối cảnh 3 chưa học] {p.name}"] = p
    return samples


def collect_sample_images():
    samples = {}
    ds = ROOT / "dataset_v9_cross_scene"
    # Lấy vài ảnh mẫu đại diện từ Valid (cảnh lạ) và Test sạch
    candidates = [
        ("Valid — Bối cảnh 3 (có đánh nhau)", ds / "valid" / "images", ds / "valid" / "labels", lambda p: p.name.startswith("danhnhau"), True),
        ("Valid — Bối cảnh 3 (bình thường)", ds / "valid" / "images", ds / "valid" / "labels", lambda p: p.name.startswith("danhnhau"), False),
        ("Valid — Hành lang ngoài (có đánh nhau)", ds / "valid" / "images", ds / "valid" / "labels", lambda p: p.name.startswith("fv1_"), True),
        ("Test sạch — Đường phố/trong nhà (có đánh nhau)", ds / "test" / "images", ds / "test" / "labels", lambda p: p.name.startswith("vv1_V_"), True),
        ("Test sạch — Sinh hoạt bình thường", ds / "test" / "images", ds / "test" / "labels", lambda p: p.name.startswith("vv1_NV_"), False),
    ]
    for label, img_dir, lbl_dir, pred, want_pos in candidates:
        if not img_dir.is_dir():
            continue
        matched = []
        for p in sorted(img_dir.iterdir()):
            if not p.is_file() or not pred(p):
                continue
            lf = lbl_dir / f"{p.stem}.txt"
            is_pos = lf.is_file() and lf.stat().st_size > 0
            if is_pos == want_pos:
                matched.append(p)
            if len(matched) >= 40:
                break
        if matched:
            pick = matched[len(matched) // 2]
            samples[f"{label} ({pick.name[:28]})"] = pick
    return samples


def process_video(
    video_path: Path,
    model,
    conf: float,
    win_size: int,
    min_hits: int,
    frame_stride: int,
    max_seconds: int,
    live_preview: bool,
    preview_slot,
    progress_bar,
    status_slot,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if src_fps <= 1 or src_fps > 120:
        src_fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    max_frames = int(max_seconds * src_fps) if max_seconds > 0 else total_frames
    if total_frames > 0 and max_frames > 0:
        limit_frames = min(total_frames, max_frames)
    elif max_frames > 0:
        limit_frames = max_frames
    else:
        limit_frames = 10**9

    out_fps = max(1.0, src_fps / frame_stride)
    tmp_dir = Path(tempfile.mkdtemp(prefix="fight_demo_"))
    raw_mp4 = tmp_dir / "raw_out.mp4"
    h264_mp4 = tmp_dir / "demo_h264.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, out_fps, (w, h))

    hit_window = deque(maxlen=win_size)
    times_sec = []
    max_confs = []
    alert_flags = []
    inf_times_ms = []

    frame_idx = 0
    processed = 0
    t_wall_start = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= limit_frames:
            break
        if frame_idx % frame_stride == 0:
            boxes, confs, ms = run_single_image(model, frame, conf)
            inf_times_ms.append(ms)
            peak_c = max(confs) if confs else 0.0
            hit = 1 if len(boxes) > 0 else 0
            hit_window.append(hit)
            hits_now = sum(hit_window)
            alert_active = hits_now >= min_hits

            t_sec = frame_idx / src_fps
            times_sec.append(t_sec)
            max_confs.append(peak_c)
            alert_flags.append(alert_active)

            cur_fps = 1000.0 / max(ms, 1e-3)
            vis = draw_boxes_bgr(
                frame,
                boxes,
                confs,
                alert_active=alert_active,
                hits_text=f"Window {hits_now}/{win_size}",
                fps_val=cur_fps,
            )
            writer.write(vis)
            processed += 1

            if live_preview and processed % 3 == 0:
                preview_slot.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), use_container_width=True)

            if limit_frames < 10**8:
                frac = min(1.0, (frame_idx + 1) / max(limit_frames, 1))
                progress_bar.progress(frac)
            status_slot.caption(
                f"Đã xử lý {processed} khung ({t_sec:.1f}s) · Tốc độ suy luận: {cur_fps:.1f} FPS ({ms:.1f} ms/khung)"
            )
        frame_idx += 1

    cap.release()
    writer.release()
    total_wall = time.perf_counter() - t_wall_start

    # Gom các khoảng thời gian cảnh báo liên tục
    events = []
    in_ev = False
    ev_start = 0.0
    ev_peak = 0.0
    for t_s, c_s, a_s in zip(times_sec, max_confs, alert_flags):
        if a_s and not in_ev:
            in_ev = True
            ev_start = t_s
            ev_peak = c_s
        elif a_s and in_ev:
            ev_peak = max(ev_peak, c_s)
        elif not a_s and in_ev:
            events.append((ev_start, t_s, ev_peak))
            in_ev = False
    if in_ev and times_sec:
        events.append((ev_start, times_sec[-1], ev_peak))

    status_slot.caption("Đang mã hóa video chuẩn H.264 để phát mượt trên trình duyệt...")
    final_mp4 = transcode_to_h264(raw_mp4, h264_mp4)
    video_bytes = final_mp4.read_bytes()

    avg_ms = float(np.mean(inf_times_ms)) if inf_times_ms else 0.0
    avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "video_bytes": video_bytes,
        "times": times_sec,
        "confs": max_confs,
        "alerts": alert_flags,
        "events": events,
        "processed_frames": processed,
        "avg_ms": avg_ms,
        "avg_fps": avg_fps,
        "peak_conf": max(max_confs) if max_confs else 0.0,
        "wall_sec": total_wall,
    }


def plot_timeline(times, confs, alerts, conf_thresh, events):
    fig, ax = plt.subplots(figsize=(10.5, 3.2), dpi=130)
    ax.plot(times, confs, color="#1d4ed8", lw=1.8, label="Độ tin cậy cao nhất mỗi khung")
    ax.axhline(conf_thresh, color="#f59e0b", ls="--", lw=1.4, label=f"Ngưỡng conf ({conf_thresh:.2f})")
    for i, (t0, t1, _) in enumerate(events):
        ax.axvspan(t0, max(t1, t0 + 0.15), color="#ef4444", alpha=0.25, label="Cảnh báo bạo lực (đã lọc chuỗi)" if i == 0 else None)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Thời gian video (giây)")
    ax.set_ylabel("Độ tin cậy (0–1)")
    ax.set_title("Biểu đồ xác suất phát hiện bạo lực theo thời gian & Bộ lọc chuỗi thời gian", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    return fig


# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Cấu hình Demo")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    st.success(f"Thiết bị chạy: **{gpu_name}**")

    model_choice = st.selectbox(
        "Chọn mô hình chính",
        list(MODEL_REGISTRY.keys()),
        index=0,
    )
    st.markdown(f"<div class='model-caption'>{MODEL_REGISTRY[model_choice]['desc']}</div>", unsafe_allow_html=True)

    conf_thresh = st.slider(
        "Ngưỡng tự tin (Confidence)",
        min_value=0.10,
        max_value=0.85,
        value=float(MODEL_REGISTRY[model_choice]["default_conf"]),
        step=0.05,
        help="Khuyến nghị: 0,35–0,45 cho RT-DETR-l và 0,33–0,35 cho YOLO11n.",
    )

    st.divider()
    st.subheader("⏱️ Bộ lọc chuỗi thời gian (Video)")
    win_size = st.slider("Cửa sổ trượt (W khung)", min_value=3, max_value=20, value=8, step=1)
    min_hits = st.slider(
        "Số khung dương tính kích hoạt cảnh báo (K)",
        min_value=1,
        max_value=win_size,
        value=min(4, win_size),
        step=1,
        help="Chỉ bật cảnh báo đỏ khi có ít nhất K khung phát hiện bạo lực trong W khung gần nhất.",
    )
    frame_stride = st.select_slider(
        "Bước nhảy khung hình (Stride)",
        options=[1, 2, 3],
        value=2,
        help="Stride = 2 xử lý nhanh gấp đôi mà vẫn giữ mượt cảnh báo CCTV.",
    )
    max_seconds = st.slider(
        "Giới hạn thời lượng xử lý (giây, 0 = cả video)",
        min_value=0,
        max_value=120,
        value=30,
        step=5,
    )

# ==============================================================================
# HEADER & TABS
# ==============================================================================
st.title("🎥 Hệ thống Phát hiện Hành vi Bạo lực trên Camera Giám sát")
st.caption("Đối chiếu trực tiếp mô hình **RT-DETR-l v10 (Transformer)** và **YOLO11n v10 (CNN)** kèm bộ lọc chuỗi thời gian chống báo giả.")

tab_video, tab_image, tab_stats = st.tabs(
    [
        "🎬 Demo Video CCTV (Chính)",
        "🖼️ Kiểm thử Ảnh đơn & So sánh 2 mô hình",
        "📊 Tổng quan Kết quả Huấn luyện & Test",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: VIDEO DEMO
# ------------------------------------------------------------------------------
with tab_video:
    col_src1, col_src2 = st.columns([1.2, 1.0])
    sample_videos = collect_sample_videos()

    with col_src1:
        source_mode = st.radio(
            "Nguồn video đầu vào:",
            ["Tải video bất kỳ từ máy tính", "Chọn nhanh video mẫu có sẵn (chưa từng học)"],
            horizontal=True,
        )

    selected_video_path = None
    tmp_upload_path = None

    if source_mode == "Tải video bất kỳ từ máy tính":
        up_vid = st.file_uploader("Chọn tệp video (.mp4, .avi, .mov, .mkv)", type=["mp4", "avi", "mov", "mkv"])
        if up_vid is not None:
            suffix = Path(up_vid.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(up_vid.read())
                tmp_upload_path = Path(tf.name)
            selected_video_path = tmp_upload_path
    else:
        if sample_videos:
            pick_label = st.selectbox("Chọn video mẫu:", list(sample_videos.keys()))
            selected_video_path = sample_videos[pick_label]
        else:
            st.warning("Chưa tìm thấy video mẫu trong `ext_test_videos/` hoặc `vid/`.")

    live_preview = st.checkbox("Hiển thị xem trước trực tiếp (Live Preview) trong lúc chạy", value=True)

    run_btn = st.button("▶️ Chạy phân tích Video", type="primary", disabled=(selected_video_path is None))

    if run_btn and selected_video_path is not None:
        model = load_model(model_choice)
        progress_bar = st.progress(0.0)
        status_slot = st.empty()
        preview_slot = st.empty()

        result = process_video(
            video_path=selected_video_path,
            model=model,
            conf=conf_thresh,
            win_size=win_size,
            min_hits=min_hits,
            frame_stride=frame_stride,
            max_seconds=max_seconds,
            live_preview=live_preview,
            preview_slot=preview_slot,
            progress_bar=progress_bar,
            status_slot=status_slot,
        )
        preview_slot.empty()
        progress_bar.progress(1.0)
        status_slot.success(f"Hoàn tất xử lý {result['processed_frames']} khung trong {result['wall_sec']:.1f} giây!")

        has_alert = len(result["events"]) > 0
        if has_alert:
            ev_str = ", ".join(f"[{t0:.1f}s → {t1:.1f}s] (max {pk:.2f})" for t0, t1, pk in result["events"])
            st.markdown(
                f"<div class='alert-box-danger'>🚨 PHÁT HIỆN HÀNH VI BẠO LỰC — {len(result['events'])} khoảng cảnh báo: {ev_str}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='alert-box-safe'>✅ AN TOÀN — Không phát hiện hành vi bạo lực vượt ngưỡng chuỗi thời gian.</div>",
                unsafe_allow_html=True,
            )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Mô hình đang chạy", MODEL_REGISTRY[model_choice]["key"].upper())
        k2.metric("Số sự kiện cảnh báo", len(result["events"]))
        k3.metric("Tốc độ suy luận", f"{result['avg_fps']:.1f} FPS", f"{result['avg_ms']:.1f} ms/khung")
        k4.metric("Độ tin cậy cao nhất", f"{result['peak_conf']:.2f}")

        st.video(result["video_bytes"], format="video/mp4")
        st.download_button(
            "⬇️ Tải video kết quả (.mp4)",
            data=result["video_bytes"],
            file_name=f"demo_{MODEL_REGISTRY[model_choice]['key']}_{selected_video_path.stem}.mp4",
            mime="video/mp4",
        )

        if result["times"]:
            fig_tl = plot_timeline(result["times"], result["confs"], result["alerts"], conf_thresh, result["events"])
            st.pyplot(fig_tl)
            plt.close(fig_tl)

# ------------------------------------------------------------------------------
# TAB 2: IMAGE DEMO & MODEL COMPARISON
# ------------------------------------------------------------------------------
with tab_image:
    img_mode = st.radio(
        "Nguồn ảnh đầu vào:",
        ["Tải ảnh bất kỳ từ máy tính", "Chọn nhanh ảnh mẫu (Valid / Test sạch)"],
        horizontal=True,
    )
    compare_both = st.checkbox("⚖️ Chạy so sánh song song cả RT-DETR-l v10 và YOLO11n v10", value=True)

    bgr_input = None
    img_caption = ""

    if img_mode == "Tải ảnh bất kỳ từ máy tính":
        up_img = st.file_uploader("Chọn tệp ảnh (.jpg, .png, .webp)", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if up_img is not None:
            pil_im = Image.open(up_img).convert("RGB")
            bgr_input = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
            img_caption = up_img.name
    else:
        sample_imgs = collect_sample_images()
        if sample_imgs:
            pick_im_label = st.selectbox("Chọn ảnh mẫu để kiểm thử ngay:", list(sample_imgs.keys()))
            bgr_input = cv2.imread(str(sample_imgs[pick_im_label]))
            img_caption = pick_im_label

    if bgr_input is not None:
        if compare_both:
            names = list(MODEL_REGISTRY.keys())
            c1, c2 = st.columns(2)
            for col, mname in zip((c1, c2), names):
                with col:
                    m = load_model(mname)
                    boxes, confs, ms = run_single_image(m, bgr_input, conf_thresh)
                    vis = draw_boxes_bgr(bgr_input, boxes, confs)
                    st.subheader(mname.split("(")[0].strip())
                    st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), use_container_width=True)
                    if boxes:
                        st.error(f"🚨 Phát hiện bạo lực ({len(boxes)} vùng · max conf = {max(confs):.2f}) · **{ms:.1f} ms**")
                    else:
                        st.success(f"✅ Bình thường (0 vùng phát hiện) · **{ms:.1f} ms**")
        else:
            m = load_model(model_choice)
            boxes, confs, ms = run_single_image(m, bgr_input, conf_thresh)
            vis = draw_boxes_bgr(bgr_input, boxes, confs)
            c1, c2 = st.columns(2)
            c1.subheader("Ảnh gốc")
            c1.image(cv2.cvtColor(bgr_input, cv2.COLOR_BGR2RGB), caption=img_caption, use_container_width=True)
            c2.subheader(f"Kết quả — {model_choice.split('(')[0].strip()}")
            c2.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), use_container_width=True)
            if boxes:
                st.markdown(
                    f"<div class='alert-box-danger'>🚨 PHÁT HIỆN BẠO LỰC: {len(boxes)} vùng (độ tin cậy cao nhất: {max(confs):.2f}) · Thời gian suy luận: {ms:.1f} ms</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='alert-box-safe'>✅ BÌNH THƯỜNG: Không phát hiện hành vi bạo lực ở ngưỡng {conf_thresh:.2f} · Thời gian suy luận: {ms:.1f} ms</div>",
                    unsafe_allow_html=True,
                )

# ------------------------------------------------------------------------------
# TAB 3: EVALUATION DASHBOARD
# ------------------------------------------------------------------------------
with tab_stats:
    st.subheader("Bảng đối chiếu chính thức RT-DETR-l v10 vs YOLO11n v10")
    st.markdown(
        """
| Tiêu chí đánh giá | **YOLO11n v10 (CNN Nano)** | **RT-DETR-l v10 (Transformer)** |
|---|---:|---:|
| Dung lượng trọng số (`best.pt`) | **5,23 MB** | 63,15 MB |
| Epoch đạt đỉnh / Tổng epoch chạy | Ep 16 / 31 | **Ep 12 / 27** |
| **Valid (`3.329` ảnh)** — `mAP@50` | **78,08%** | 76,15% |
| **Valid (`3.329` ảnh)** — `mAP@50-95` | 51,97% | **55,82%** |
| **Valid (`3.329` ảnh)** — `Precision` / `Recall` | 73,08% / **73,06%** | **79,25%** / 68,73% |
| **Valid — Hành lang ngoài (`@0,35`)** | P = 96,5% · R = 62,5% | **P = 96,9% · R = 72,0%** |
| **Test sạch (`1.730` ảnh đời thực)** — Cấp khung `@0,35` | P = 96,48% · R = 56,96% · F1 = 71,63% | **P = 95,42% · R = 69,90% · F1 = 80,69%** |
| **Test sạch (`1.730` ảnh)** — Cấp hộp `mAP@50` / `P` | 27,05% / 37,63% | **34,07% / 55,18%** |
| **Tốc độ thực tế (`batch=1`, RTX 3050)** | **69,6 FPS** (14,4 ms/ảnh) | **17,4 FPS** (57,4 ms/ảnh) |
        """
    )

    st.divider()
    st.subheader("Biểu đồ phân tích trực quan")
    chart_options = {
        "So sánh TEST sạch (1.730 ảnh) — Cấp hộp & Cấp khung hình": ROOT / "ket_qua_test_sach_doi_thuc" / "so_sanh_yolo11n_vs_rtdetr_test.png",
        "RT-DETR-l v10 — Đường cong Hàm mất mát & Điểm nhiễu": ROOT / "ket_qua_rtdetr_l_v10_adamw" / "analysis_plots" / "01_loss_curves_and_noise.png",
        "RT-DETR-l v10 — Overfitting Gap & Phần dư": ROOT / "ket_qua_rtdetr_l_v10_adamw" / "analysis_plots" / "02_overfitting_gap_and_residuals.png",
        "RT-DETR-l v10 — Chỉ số Precision / Recall / mAP / F1": ROOT / "ket_qua_rtdetr_l_v10_adamw" / "analysis_plots" / "03_metrics_evaluation.png",
        "RT-DETR-l v10 — PR, F1, Precision & Confusion Matrix (Valid)": ROOT / "ket_qua_rtdetr_l_v10_adamw" / "analysis_plots" / "04_best_valid_curves_collage.png",
        "YOLO11n v10 — Đường cong Hàm mất mát & Điểm nhiễu": ROOT / "ket_qua_yolo11n_v10_adamw" / "analysis_plots" / "01_loss_curves_and_noise.png",
        "YOLO11n v10 — Overfitting Gap & Phần dư": ROOT / "ket_qua_yolo11n_v10_adamw" / "analysis_plots" / "02_overfitting_gap_and_residuals.png",
        "YOLO11n v10 — PR, F1, Precision & Confusion Matrix (Valid)": ROOT / "ket_qua_yolo11n_v10_adamw" / "analysis_plots" / "04_best_valid_curves_collage.png",
    }
    available_charts = {k: v for k, v in chart_options.items() if v.is_file()}
    if available_charts:
        pick_chart = st.selectbox("Chọn biểu đồ muốn trình chiếu:", list(available_charts.keys()))
        st.image(str(available_charts[pick_chart]), use_container_width=True)
