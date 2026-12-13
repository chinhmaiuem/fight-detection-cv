r"""
Đánh giá chính thức 1 lần duy nhất trên tập TEST độc lập (2.779 ảnh Violence.v1i)
cho 2 mô hình trên cùng bộ dữ liệu dataset_v10_cross_scene:
  1. YOLO11n v10 (ket_qua_yolo11n_v10_adamw/weights/best.pt)
  2. RT-DETR-l v10 (ket_qua_rtdetr_l_v10_adamw/weights/best.pt)

Chạy trực tiếp trên GPU máy cục bộ (RTX 3050 — miễn phí, không tốn Compute Units Colab):
    .\.venv\Scripts\python.exe d:\CV\danh_gia_tap_test.py
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import RTDETR, YOLO

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset_v9_cross_scene"
OUT_DIR = ROOT / "ket_qua_test_sach_doi_thuc"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Tạo data_local.yaml chuẩn đường dẫn Windows cho val(split='test')
LOCAL_YAML = OUT_DIR / "data_local_test.yaml"
LOCAL_YAML.write_text(
    f"path: {DATA_DIR.as_posix()}\n"
    "train: train/images\n"
    "val: valid/images\n"
    "test: test/images\n"
    "nc: 1\n"
    "names: ['fight']\n",
    encoding="utf-8",
)

MODELS = [
    {
        "key": "yolo11n_v10_adamw",
        "label": "YOLO11n v10",
        "cls": YOLO,
        "weights": ROOT / "ket_qua_yolo11n_v10_adamw" / "weights" / "best.pt",
        "batch_val": 16,
        "batch_pred": 16,
        "opt_conf": 0.33,
    },
    {
        "key": "rtdetr_l_v10_adamw",
        "label": "RT-DETR-l v10",
        "cls": RTDETR,
        "weights": ROOT / "ket_qua_rtdetr_l_v10_adamw" / "weights" / "best.pt",
        "batch_val": 8,
        "batch_pred": 8,
        "opt_conf": 0.45,
    },
]


def eval_frame_level(model, img_paths, lbl_dir, conf, batch_size):
    tp = fp = tn = fn = 0
    for i in range(0, len(img_paths), batch_size):
        batch = img_paths[i : i + batch_size]
        imgs = [cv2.imread(str(p)) for p in batch]
        preds = model.predict(imgs, imgsz=640, conf=conf, device=0, verbose=False)
        for p, r in zip(batch, preds):
            lf = lbl_dir / f"{p.stem}.txt"
            gt = lf.is_file() and lf.stat().st_size > 0
            det = r.boxes is not None and len(r.boxes) > 0
            if gt and det:
                tp += 1
            elif gt and not det:
                fn += 1
            elif not gt and det:
                fp += 1
            else:
                tn += 1
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    fpr = fp / max(fp + tn, 1)
    return {
        "conf": conf,
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "FPR": round(fpr, 5),
    }


def main():
    test_img_dir = DATA_DIR / "test" / "images"
    test_lbl_dir = DATA_DIR / "test" / "labels"
    test_imgs = sorted(p for p in test_img_dir.iterdir() if p.is_file())
    print(f"[i] Tập TEST: {len(test_imgs)} ảnh tại {test_img_dir}")

    bench_imgs = [cv2.imread(str(p)) for p in test_imgs[:150]]
    all_results = {}

    for cfg in MODELS:
        key = cfg["key"]
        label = cfg["label"]
        weights = cfg["weights"]
        if not weights.is_file():
            raise FileNotFoundError(f"Không tìm thấy trọng số: {weights}")

        print("\n" + "=" * 82)
        print(f"[+] Đang chấm tập TEST cho: {label} ({weights})")
        print("=" * 82)
        model = cfg["cls"](str(weights))

        # 1. Official val(split='test')
        res = model.val(
            data=str(LOCAL_YAML),
            split="test",
            imgsz=640,
            batch=cfg["batch_val"],
            device=0,
            project=str(OUT_DIR),
            name=f"test_eval_{key}",
            exist_ok=True,
        )
        p = float(res.box.mp)
        r = float(res.box.mr)
        f1 = 2 * p * r / max(p + r, 1e-12)
        box_metrics = {
            "mAP50": round(float(res.box.map50), 5),
            "mAP50_95": round(float(res.box.map), 5),
            "precision": round(p, 5),
            "recall": round(r, 5),
            "f1": round(f1, 5),
        }

        # 2. Tốc độ suy luận batch=1 chuẩn luồng CCTV thực tế
        for _ in range(5):
            model.predict(bench_imgs[0], imgsz=640, conf=0.35, device=0, verbose=False)
        t0 = time.perf_counter()
        for im in bench_imgs:
            model.predict(im, imgsz=640, conf=0.35, device=0, verbose=False)
        dt = time.perf_counter() - t0
        fps_b1 = len(bench_imgs) / dt
        ms_b1 = (dt / len(bench_imgs)) * 1000.0

        # 3. Đánh giá cấp khung hình tại conf=0.35 và ngưỡng tối ưu Valid của mỗi mô hình
        frame_035 = eval_frame_level(model, test_imgs, test_lbl_dir, 0.35, cfg["batch_pred"])
        frame_opt = eval_frame_level(model, test_imgs, test_lbl_dir, cfg["opt_conf"], cfg["batch_pred"])

        # 4. Ghép 4 biểu đồ TEST của mô hình
        eval_dir = OUT_DIR / f"test_eval_{key}"
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        fig.suptitle(f"Biểu đồ đánh giá trên tập TEST sạch ({len(test_imgs)} ảnh đời thực) — {label}", fontsize=14, fontweight="bold")
        for ax, (t, fp_img) in zip(
            axes.flat,
            [
                ("PR Curve (TEST)", eval_dir / "BoxPR_curve.png"),
                ("F1 Curve (TEST)", eval_dir / "BoxF1_curve.png"),
                ("Precision Curve (TEST)", eval_dir / "BoxP_curve.png"),
                ("Confusion Matrix Normalized (TEST)", eval_dir / "confusion_matrix_normalized.png"),
            ],
        ):
            if fp_img.is_file():
                ax.imshow(mpimg.imread(str(fp_img)))
            ax.set_title(t, fontweight="bold")
            ax.axis("off")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(OUT_DIR / f"collage_test_{key}.png", dpi=250)
        plt.close(fig)

        all_results[key] = {
            "label": label,
            "weights": str(weights),
            "size_mb": round(weights.stat().st_size / (1024 * 1024), 2),
            "official_test_box": box_metrics,
            "frame_conf_035": frame_035,
            "frame_conf_valid_opt": frame_opt,
            "speed_batch1": {"fps": round(fps_b1, 2), "ms_per_img": round(ms_b1, 2)},
        }

        print(
            f"  [Box TEST]   mAP50={box_metrics['mAP50']*100:.2f}% | "
            f"mAP50-95={box_metrics['mAP50_95']*100:.2f}% | "
            f"P={box_metrics['precision']*100:.2f}% | R={box_metrics['recall']*100:.2f}% | F1={box_metrics['f1']*100:.2f}%"
        )
        print(
            f"  [Frame 0.35] TP={frame_035['TP']} FN={frame_035['FN']} FP={frame_035['FP']} TN={frame_035['TN']} | "
            f"P={frame_035['precision']*100:.2f}% R={frame_035['recall']*100:.2f}% FPR={frame_035['FPR']*100:.2f}%"
        )
        print(f"  [Speed b=1]  {fps_b1:.1f} FPS ({ms_b1:.2f} ms/ảnh)")

    # Lưu JSON đối sánh tổng hợp
    summary_path = OUT_DIR / "ket_qua_test_so_sanh.json"
    summary_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Vẽ biểu đồ cột đối chiếu YOLO11n vs RT-DETR-l trên TEST
    y_res = all_results["yolo11n_v10_adamw"]["official_test_box"]
    r_res = all_results["rtdetr_l_v10_adamw"]["official_test_box"]
    metrics_names = ["mAP@50", "mAP@50-95", "Precision", "Recall", "F1-Score"]
    y_vals = [y_res["mAP50"] * 100, y_res["mAP50_95"] * 100, y_res["precision"] * 100, y_res["recall"] * 100, y_res["f1"] * 100]
    r_vals = [r_res["mAP50"] * 100, r_res["mAP50_95"] * 100, r_res["precision"] * 100, r_res["recall"] * 100, r_res["f1"] * 100]

    x = np.arange(len(metrics_names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 5.5))
    b1 = ax.bar(x - w / 2, y_vals, w, label="YOLO11n v10", color="#1f77b4")
    b2 = ax.bar(x + w / 2, r_vals, w, label="RT-DETR-l v10", color="#d62728")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontweight="bold")
    ax.set_ylabel("Phần trăm (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Đối sánh YOLO11n v10 vs RT-DETR-l v10 trên tập TEST sạch ({len(test_imgs)} ảnh đời thực)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "so_sanh_yolo11n_vs_rtdetr_test.png", dpi=250)
    plt.close(fig)

    print(f"\n[✓] Hoàn tất đánh giá TEST! Kết quả lưu tại: {OUT_DIR}")


if __name__ == "__main__":
    main()
