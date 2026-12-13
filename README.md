# CCTV Fight Detection — Cross-Scene Benchmarking (RT-DETR-l vs. YOLO11n) & Temporal Web Demo

> **Status:** Active / Work in Progress — core cross-scene dataset curation (v10), dual-architecture training & independent real-world test evaluation, custom annotation QA tool, and Streamlit real-time temporal demo are completed. Ongoing work focuses on expanding night/crowded scenes, ensemble evaluation, and temporal/pose extensions.

An end-to-end computer vision pipeline for real-time **fight / violence detection** (`0: fight`) on surveillance video, comparing a CNN-Transformer detector (**RT-DETR-l**) against a lightweight CNN detector (**YOLO11n**) under a strict **0% scene-overlap cross-scene split**, paired with a **2-stage temporal sliding-window filter** to suppress single-frame false alarms.

![Clean Real-World Test Comparison — YOLO11n v10 vs RT-DETR-l v10](ket_qua_test_sach_doi_thuc/so_sanh_yolo11n_vs_rtdetr_test.png)

---

## 1. Key Highlights

- **Leakage-Free Cross-Scene Dataset (`dataset_v10_cross_scene`, 14,914 images / 11,572 boxes):** Strict scene and source-video isolation across Train, Valid, and Test (0% frame/camera overlap), near-50/50 domain balancing between self-recorded scenes and public CCTV data, **dHash** near-duplicate filtering, 339 hard negatives, and manual content-based auditing of 310 test videos.
- **Custom Local Fast-Review QA Tool:** Built a lightweight HTML + Python + SQLite bounding-box review server (`dataset_audit/fast_review/`) and strict validation packager (`zip_dataset_v10.py`) to inspect, edit, and verify label integrity.
- **Dual-Architecture Benchmarking:** Trained and compared **RT-DETR-l** (32M params, NMS-free Transformer) vs. **YOLO11n** (2.6M params, CNN) with `AdamW`, cosine LR schedule, and early stopping (`patience=15`), plus TensorBoard EMA smoothing & loss-spike diagnostics (`xuat_tensorboard.py`).
- **Real-Time Temporal Filtering & Web Demo:** Built a Streamlit app (`app_demo.py`) and CLI tool (`detect_video_temporal.py`) combining confidence thresholding with a **Temporal Sliding Window** ($W=8, K=4, \text{stride}=2$) and `ffmpeg` H.264 transcoding for browser playback.

---

## 2. Dataset Design (`dataset_v10_cross_scene`)

The task is formulated as single-class object detection (`0: fight`), with normal-activity frames assigned empty label files (0 boxes) to explicitly teach false-alarm suppression.

| Split | Source / Camera Scene | Total Images | Positive | Negative | Boxes |
|---|---|---:|---:|---:|---:|
| **Train** | Scene 1 — Self-recorded Alley (`stride=2` on positives) | 2,587 | 1,248 | 1,339 | 1,351 |
| **Train** | Scene 2 — Self-recorded Courtyard (`stride=2` on positives) | 2,330 | 1,296 | 1,034 | 1,495 |
| **Train** | External `violence detection.v1i` | 1,778 | 880 | 898 | 930 |
| **Train** | External `Violence Detection.v2i` (dHash deduplicated) | 2,821 | 2,820 | 1 | 3,099 |
| **Train** | Hard Negatives (`hard_negatives_way3`) | 339 | 0 | 339 | 0 |
| **Train Total** | *49.89% self-recorded / 50.11% external · 36.64% negative* | **9,855** | **6,244** | **3,611** | **6,875** |
| **Valid** | Scene 3 — Unseen Elevated Courtyard (self-recorded) | 3,058 | 2,166 | 892 | 2,745 |
| **Valid** | External `fight.v1i` (hallway CCTV) | 271 | 264 | 7 | 264 |
| **Valid Total** | *0% camera overlap with Train · 27.01% negative* | **3,329** | **2,430** | **899** | **3,009** |
| **Test (Clean)** | External `Violence.v1i` — 189 real-world CCTV videos | **1,730** | **1,638** | **92** | **1,688** |
| **Overall** | **Final Clean Dataset** | **14,914** | **10,312** | **4,602** | **11,572** |

### Independent Test Set Audit (Content-Only Cleaning)
Starting from `Violence.v1i` (2,779 images across 310 videos after removing 55 RLVS images overlapping with Train), manual video-level inspection identified **121 off-domain broadcast sports/entertainment videos (1,049 images, 37.7%)** — including ice hockey (678), UFC/MMA/boxing (124), baseball/basketball/football (107), Olympic/individual sports (120), and film/vlog clips (20). These were excluded strictly by domain content criteria (independent of model predictions), leaving **1,730 real-world street/indoor/parking-lot frames across 189 videos**. Both raw (`ket_qua_test_chinh_thuc/`) and clean (`ket_qua_test_sach_doi_thuc/`) evaluations are preserved in this repository for transparency.

---

## 3. Training Setup & Results

### Hyperparameters (`AdamW`, `640×640`, Cosine LR, Early Stopping `patience=15`)
| Parameter | YOLO11n v10 | RT-DETR-l v10 | Notes |
|---|---|---|---|
| Pretrained Backbone | `yolo11n.pt` (2.6M) | `rtdetr-l.pt` (32M) | COCO pretrained weights |
| Image Size / Batch | `640×640` / `32` | `640×640` / `16` | Tuned for Colab GPU VRAM |
| Max Epochs / Patience | `100` / `15` | `50` / `15` | Matched cosine cycle for Transformer |
| Optimizer & LR (`lr0` / `lrf`) | `AdamW` (`1e-3` / `0.01`) | `AdamW` (`1e-4` / `0.01`) | 10× smaller LR for Transformer stability |
| Weight Decay | `0.001` | `0.0005` | Regularization across multi-domain data |
| Augmentation | `mosaic=1.0`, `mixup=0.1`, `degrees=5.0`, `scale=0.6` | `mosaic=1.0`, `mixup=0.0`, `degrees=0.0`, `scale=0.5` | Disabled rotation on RT-DETR for tighter boxes; Mosaic closed in last 10 epochs |

### Cross-Scene Validation Results (3,329 Unseen Images)
| Metric (`best.pt`) | YOLO11n v10 | RT-DETR-l v10 |
|---|---:|---:|
| Best Epoch / Total Epochs | Ep 16 / 31 | **Ep 12 / 27** |
| Box `mAP@50` | **78.08%** | 76.15% |
| Box `mAP@50-95` | 51.97% | **55.82%** |
| Box Precision / Recall | 73.08% / **73.06%** | **79.25%** / 68.73% |
| Peak F1 (Optimal Conf) | 73.37% (`0.333`) | **73.67%** (`0.456`) |
| Smoothed Loss Gap (`EMA=0.65`, end) | **+0.299** *(9.1× lower vs. unbalanced baseline)* | +0.842 |
| Unseen External Hallway (`ext_fight_v1`, `conf=0.35`) | P = 96.5% · R = 62.5% | **P = 96.9% · R = 72.0%** |

### Independent Clean Real-World Test Results (1,730 Images / 189 Videos · RTX 3050 Laptop, `batch=1`)
| Evaluation Metric | YOLO11n v10 | RT-DETR-l v10 | Delta (RT − YOLO) |
|---|---:|---:|---:|
| **Frame-level Precision** (`conf=0.35`) | **96.48%** | 95.42% | −1.06% |
| **Frame-level Recall** (`conf=0.35`) | 56.96% | **69.90%** | **+12.94%** |
| **Frame-level F1-Score** (`conf=0.35`) | 71.63% | **80.69%** | **+9.06%** |
| **Box `mAP@50`** | 27.05% | **34.07%** | **+7.02%** |
| **Box `mAP@50-95`** | 8.56% | **13.60%** | **+5.04%** |
| **Box Precision / Recall** | 37.63% / 37.62% | **55.18%** / **38.27%** | +17.55% / +0.65% |
| **Inference Speed (`batch=1`)** | **69.6 FPS** (14.4 ms) | **17.4 FPS** (57.4 ms) | YOLO 4.0× faster |
| **Checkpoint Size (`best.pt`)** | **5.23 MB** | 63.15 MB | YOLO 12.1× smaller |

### Error Analysis: Why Frame-level F1 (80.69%) Exceeds Box mAP@50 (34.07%)
Stratified IoU analysis across 410 positive images sampled from all 189 clean test videos (`RT-DETR-l`, `conf=0.35`) showed:
- **44.6%** achieved $\text{IoU} \ge 0.50$.
- **21.9%** ($0.10 \le \text{IoU} < 0.50$) correctly localized the altercation but missed the `IoU=0.50` bar due to **annotation-convention mismatch** (external Roboflow boxes frequently cropped limbs/half-bodies, whereas the model predicted full-body interaction boxes matching the training convention).
- **5.1%** were true localization misses; **28.3%** were missed detections mostly in shaky vertical phone clips with black sidebars or low-light nighttime footage.

---

## 4. Two-Stage Temporal Filtering & Streamlit Web Demo

Single-frame object detectors can emit brief 1–2 frame false positives on benign interactions (passing by, handshakes). Both `app_demo.py` and `detect_video_temporal.py` apply a two-stage filter:

1. **Stage 1 — Per-frame Confidence Gate:** Mark frame $t$ as positive ($h_t = 1$) if at least one `fight` box has $\text{conf} \ge \tau$ (default `0.40` for RT-DETR-l, `0.35` for YOLO11n).
2. **Stage 2 — Temporal Sliding Window Voting:** Maintain a rolling queue of the latest $W$ sampled frames and trigger `ALERT: FIGHT DETECTED` only when:
   $$\text{Alert}_t = \mathbb{I}\!\left(\sum_{i=t-W+1}^{t} h_i \ge K\right)$$
   Default Web Demo settings ($W=8, K=4, \text{stride}=2$) suppress isolated 1–2 frame glitches while alerting on real altercations lasting $\ge 0.3\text{s}$ and tolerating brief occlusions.

### Streamlit Web App (`app_demo.py`) Features
- **Tab 1 — CCTV Video Demo:** Upload `.mp4/.avi/.mov/.mkv`, live preview during inference, annotated H.264 output video with status banner, alert timestamp intervals `[t_start → t_end]`, downloadable `.mp4`, and per-second confidence timeline plot.
- **Tab 2 — Single-Image Testing & Side-by-Side Comparison:** Instant side-by-side comparison of RT-DETR-l vs. YOLO11n detections and latency (`ms`).
- **Tab 3 — Evaluation Dashboard:** Interactive viewer for training loss curves, overfitting gap plots, PR/F1 curves, confusion matrices, and clean test comparisons.

---

## 5. Repository Structure

```text
fight-detection-cv/
├── app_demo.py                              # Streamlit Web Demo (video, image compare, metrics)
├── detect_video_temporal.py                 # CLI video inference with temporal voting & JSON event logs
├── danh_gia_tap_test.py                     # Independent test evaluation script (box + frame-level + FPS)
├── xuat_tensorboard.py                      # Export training CSVs & charts to TensorBoard logs
├── zip_dataset_v10.py                       # Label schema validator & dataset packager for Colab
├── Huan_luyen_YOLO11_v10_Colab.ipynb        # Colab training notebook — YOLO11n v10 (AdamW)
├── Huan_luyen_RTDETR_v10_Colab.ipynb        # Colab training notebook — RT-DETR-l v10 (AdamW)
├── dataset_audit/
│   └── fast_review/                         # Custom local HTML/Python/SQLite bounding-box review tool
├── ket_qua_yolo11n_v10_adamw/               # YOLO11n v10 logs, plots, curves & best.pt (5.23 MB)
├── ket_qua_rtdetr_l_v10_adamw/              # RT-DETR-l v10 logs, plots, curves (best.pt via Releases)
├── ket_qua_yolo11n_v9_100ep/                # Baseline v9 100-epoch ablation logs & plots
├── ket_qua_test_sach_doi_thuc/              # Clean real-world test metrics (1,730 images) & plots
├── ket_qua_test_chinh_thuc/                 # Unfiltered raw test metrics (2,779 images) & plots
├── requirements.txt
└── .gitignore
```

---

## 6. Quick Start

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Launch Streamlit Web Demo (YOLO11n v10 weights are included; add RT-DETR-l best.pt from Releases for both models)
streamlit run app_demo.py

# 3. Run CLI temporal inference on a video
python detect_video_temporal.py --source path/to/video.mp4 --weights ket_qua_yolo11n_v10_adamw/weights/best.pt --conf 0.35 --window 8 --min-votes 4 --stride 2
```
- **Download RT-DETR-l v10 weights (`best.pt`, 63.15 MB):** [Download from GitHub Releases](https://github.com/chinhmaiuem/fight-detection-cv/releases/download/v1.0/best.pt) and place at `ket_qua_rtdetr_l_v10_adamw/weights/best.pt`.
---

## 7. Current Limitations & Roadmap (Work in Progress)
- **Known Limitations:** Reduced recall on crowded low-resolution (`320×240`) or dark handheld clips; occasional single-frame confusion on close friendly interactions (hugging/handshakes).
- **Planned Next Steps:**
  1. Collect additional fixed-camera nighttime and crowded-scene negatives/positives.
  2. Evaluate RT-DETR-l + YOLO11n ensemble fusion to combine Transformer precision with CNN low-resolution robustness.
  3. Incorporate multi-frame motion / pose-sequence features (e.g., YOLO-Pose + temporal classifier) to distinguish friendly contact from actual violence.
