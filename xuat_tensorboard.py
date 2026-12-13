r"""
Chuyển đổi toàn bộ results.csv (và ảnh đánh giá) của các đợt huấn luyện YOLO11n / RT-DETR-l
sang định dạng log chuẩn TensorBoard (d:\CV\tb_logs) để:
  1. Vẽ CHỒNG trực tiếp đường Train và đường Val lên CÙNG MỘT BIỂU ĐỒ cho từng hàm Loss.
  2. So sánh CHỒNG trực tiếp YOLO11n v10, RT-DETR-l v10 và YOLO11n v9 trên cùng các biểu đồ Metrics & Loss Gap.
  3. Dùng thanh trượt Smoothing của TensorBoard (khuyên dùng 0.60 - 0.75) để làm mịn quan sát xu hướng.

Chạy cập nhật log:
    .\.venv\Scripts\python.exe d:\CV\xuat_tensorboard.py
"""
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parent
TB_DIR = ROOT / "tb_logs"


def read_csv_rows(csv_path: Path):
    with csv_path.open(encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            rows.append({k.strip(): float(v) for k, v in r.items()})
    return rows


def add_image_if_exists(writer: SummaryWriter, tag: str, img_path: Path, step: int = 0):
    if not img_path.is_file():
        return
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Resize max width 1200 để load nhanh trên trình duyệt
    h, w = rgb.shape[:2]
    if w > 1200:
        nh = int(round(h * 1200 / w))
        rgb = cv2.resize(rgb, (1200, nh), interpolation=cv2.INTER_AREA)
    writer.add_image(tag, rgb, global_step=step, dataformats="HWC")


def ema_series(vals, weight=0.65):
    out = []
    last = vals[0]
    for v in vals:
        last = weight * last + (1.0 - weight) * v
        out.append(last)
    return out


def export_yolo_run(prefix: str, section: str, run_dir: Path, compare_name: str):
    csv_path = run_dir / "results.csv"
    if not csv_path.is_file():
        print(f"[SKIP] Không thấy {csv_path}")
        return None
    rows = read_csv_rows(csv_path)

    w_tr = SummaryWriter(log_dir=str(TB_DIR / f"{prefix}_Train"))
    w_va = SummaryWriter(log_dir=str(TB_DIR / f"{prefix}_Val"))
    w_cmp = SummaryWriter(log_dir=str(TB_DIR / f"00_So_sanh_{compare_name}"))

    tr_tots, va_tots, tr_clss, va_clss = [], [], [], []
    for r in rows:
        ep = int(r["epoch"])
        tr_b, va_b = r["train/box_loss"], r["val/box_loss"]
        tr_c, va_c = r["train/cls_loss"], r["val/cls_loss"]
        tr_d, va_d = r["train/dfl_loss"], r["val/dfl_loss"]
        tr_tot = tr_b + tr_c + tr_d
        va_tot = va_b + va_c + va_d
        tr_tots.append(tr_tot)
        va_tots.append(va_tot)
        tr_clss.append(tr_c)
        va_clss.append(va_c)

        # Cặp Train vs Val trên CÙNG 1 biểu đồ
        w_tr.add_scalar(f"{section}/1_Box_Loss", tr_b, ep)
        w_va.add_scalar(f"{section}/1_Box_Loss", va_b, ep)

        w_tr.add_scalar(f"{section}/2_Cls_Loss", tr_c, ep)
        w_va.add_scalar(f"{section}/2_Cls_Loss", va_c, ep)

        w_tr.add_scalar(f"{section}/3_DFL_Loss", tr_d, ep)
        w_va.add_scalar(f"{section}/3_DFL_Loss", va_d, ep)

        w_tr.add_scalar(f"{section}/4_Total_Loss", tr_tot, ep)
        w_va.add_scalar(f"{section}/4_Total_Loss", va_tot, ep)

        # So sánh chung giữa các mô hình
        p = r["metrics/precision(B)"]
        rec = r["metrics/recall(B)"]
        f1 = 2 * p * rec / max(p + rec, 1e-12)
        w_cmp.add_scalar("0_So_sanh_Metrics/mAP50", r["metrics/mAP50(B)"] * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Metrics/mAP50-95", r["metrics/mAP50-95(B)"] * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Metrics/Precision", p * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Metrics/Recall", rec * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Metrics/F1-Score", f1 * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Chuan_doan/Loss_Gap_Val_tru_Train", va_tot - tr_tot, ep)
        w_cmp.add_scalar("0_So_sanh_Chuan_doan/Val_Cls_Loss", va_c, ep)
        w_cmp.add_scalar("0_So_sanh_Chuan_doan/Learning_Rate", r["lr/pg0"], ep)

    # Ghi thêm ảnh biểu đồ đánh giá vào tab IMAGES
    add_image_if_exists(w_cmp, f"{compare_name}/PR_F1_ConfusionMatrix_Valid", run_dir / "analysis_plots" / "04_best_valid_curves_collage.png")
    add_image_if_exists(w_cmp, f"{compare_name}/Val_Batch_Pred", run_dir / "valid_eval_best" / "val_batch2_pred.jpg")

    w_tr.close()
    w_va.close()
    w_cmp.close()

    sm_tr = ema_series(tr_tots, 0.65)
    sm_va = ema_series(va_tots, 0.65)
    sm_tr_c = ema_series(tr_clss, 0.65)
    sm_va_c = ema_series(va_clss, 0.65)
    return {
        "epochs": len(rows),
        "ema065_total_gap_last": round(sm_va[-1] - sm_tr[-1], 3),
        "ema065_total_gap_min": round(min(v - t for v, t in zip(sm_va, sm_tr)), 3),
        "ema065_cls_gap_last": round(sm_va_c[-1] - sm_tr_c[-1], 3),
    }


def export_rtdetr_run(prefix: str, section: str, run_dir: Path, compare_name: str):
    csv_path = run_dir / "results.csv"
    if not csv_path.is_file():
        print(f"[SKIP] Không thấy {csv_path}")
        return None
    rows = read_csv_rows(csv_path)

    w_tr = SummaryWriter(log_dir=str(TB_DIR / f"{prefix}_Train"))
    w_va = SummaryWriter(log_dir=str(TB_DIR / f"{prefix}_Val"))
    w_cmp = SummaryWriter(log_dir=str(TB_DIR / f"00_So_sanh_{compare_name}"))

    tr_tots, va_tots, tr_clss, va_clss = [], [], [], []
    for r in rows:
        ep = int(r["epoch"])
        tr_g, va_g = r["train/giou_loss"], r["val/giou_loss"]
        tr_c, va_c = r["train/cls_loss"], r["val/cls_loss"]
        tr_l, va_l = r["train/l1_loss"], r["val/l1_loss"]
        tr_tot = tr_g + tr_c + tr_l
        va_tot = va_g + va_c + va_l
        tr_tots.append(tr_tot)
        va_tots.append(va_tot)
        tr_clss.append(tr_c)
        va_clss.append(va_c)

        # Cặp Train vs Val trên CÙNG 1 biểu đồ
        w_tr.add_scalar(f"{section}/1_GIoU_Loss", tr_g, ep)
        w_va.add_scalar(f"{section}/1_GIoU_Loss", va_g, ep)

        w_tr.add_scalar(f"{section}/2_Cls_Loss", tr_c, ep)
        w_va.add_scalar(f"{section}/2_Cls_Loss", va_c, ep)

        w_tr.add_scalar(f"{section}/3_L1_Box_Loss", tr_l, ep)
        w_va.add_scalar(f"{section}/3_L1_Box_Loss", va_l, ep)

        w_tr.add_scalar(f"{section}/4_Total_Loss", tr_tot, ep)
        w_va.add_scalar(f"{section}/4_Total_Loss", va_tot, ep)

        # So sánh chung giữa các mô hình
        p = r["metrics/precision(B)"]
        rec = r["metrics/recall(B)"]
        f1 = 2 * p * rec / max(p + rec, 1e-12)
        w_cmp.add_scalar("0_So_sanh_Metrics/mAP50", r["metrics/mAP50(B)"] * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Metrics/mAP50-95", r["metrics/mAP50-95(B)"] * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Metrics/Precision", p * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Metrics/Recall", rec * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Metrics/F1-Score", f1 * 100.0, ep)
        w_cmp.add_scalar("0_So_sanh_Chuan_doan/Loss_Gap_Val_tru_Train", va_tot - tr_tot, ep)
        w_cmp.add_scalar("0_So_sanh_Chuan_doan/Val_Cls_Loss", va_c, ep)
        w_cmp.add_scalar("0_So_sanh_Chuan_doan/Learning_Rate", r["lr/pg0"], ep)

    add_image_if_exists(w_cmp, f"{compare_name}/PR_F1_ConfusionMatrix_Valid", run_dir / "analysis_plots" / "04_best_valid_curves_collage.png")
    add_image_if_exists(w_cmp, f"{compare_name}/Test_So_Sanh_2_Mo_Hinh", ROOT / "ket_qua_test_sach_doi_thuc" / "so_sanh_yolo11n_vs_rtdetr_test.png")

    w_tr.close()
    w_va.close()
    w_cmp.close()

    sm_tr = ema_series(tr_tots[1:], 0.65)  # bỏ ep 1 warmup spike
    sm_va = ema_series(va_tots[1:], 0.65)
    sm_tr_c = ema_series(tr_clss[1:], 0.65)
    sm_va_c = ema_series(va_clss[1:], 0.65)
    return {
        "epochs": len(rows),
        "ema065_total_gap_last": round(sm_va[-1] - sm_tr[-1], 3),
        "ema065_total_gap_min": round(min(v - t for v, t in zip(sm_va, sm_tr)), 3),
        "ema065_cls_gap_last": round(sm_va_c[-1] - sm_tr_c[-1], 3),
    }


def main():
    if TB_DIR.exists():
        shutil.rmtree(TB_DIR)
    TB_DIR.mkdir(parents=True, exist_ok=True)

    s1 = export_yolo_run("01_YOLO11n_v10", "1_YOLO11n_v10_Loss", ROOT / "ket_qua_yolo11n_v10_adamw", "YOLO11n_v10")
    s2 = export_rtdetr_run("02_RTDETR_l_v10", "2_RTDETR_l_v10_Loss", ROOT / "ket_qua_rtdetr_l_v10_adamw", "RTDETR_l_v10")
    s3 = export_yolo_run("03_YOLO11n_v9_100ep", "3_YOLO11n_v9_Loss", ROOT / "ket_qua_yolo11n_v9_100ep", "YOLO11n_v9_100ep")

    print("[OK] Đã xuất log TensorBoard sạch tại:", TB_DIR)
    print("  YOLO11n v10 (EMA 0.65):", s1)
    print("  RT-DETR-l v10 (EMA 0.65):", s2)
    print("  YOLO11n v9 100ep (EMA 0.65):", s3)


if __name__ == "__main__":
    main()
