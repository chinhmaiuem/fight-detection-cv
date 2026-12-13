"""Video Fight Detection with Sliding Window Temporal Voting & Event Logging.

Usage:
    python detect_video_temporal.py --source vid/danhnhau2s_1_10m.mp4 vid/danhnhau5s_3_20m.mp4 --save-json runs/fight/yolo11n_colab_run/video_eval_results.json
"""

from collections import deque
from pathlib import Path
import argparse
import json
import sys
import time

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Fight Detection on Video with Temporal Filtering")
    parser.add_argument(
        "--source",
        nargs="+",
        required=True,
        help="Path(s) to input MP4 video file(s) or directory",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="weights/best_yolo11n_v7.pt",
        help="Path to YOLO model weights",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="Per-frame confidence threshold (default: 0.40 based on Golden F1 peak)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=15,
        help="Sliding window length in sampled steps (default: 15)",
    )
    parser.add_argument(
        "--min-votes",
        type=int,
        default=8,
        help="Minimum positive frames inside window to trigger ALARM_FIGHT (default: 8)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=3,
        help="Process every N-th frame (default: 3 -> 10 FPS on 30 FPS video)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size (default: 640)",
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default="",
        help="Optional directory to save annotated output videos",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default="",
        help="Optional JSON file path to save structured evaluation summary",
    )
    return parser.parse_args()


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def collect_videos(sources):
    videos = []
    for s in sources:
        p = Path(s)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_dir():
            videos.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS))
        elif p.is_file():
            videos.append(p)
        else:
            raise FileNotFoundError(f"Video source not found: {s}")
    return videos


def extract_segments(timeline_flags, fps):
    """Convert list of (frame_idx, flag, max_conf) into contiguous event segments."""
    events = []
    in_event = False
    start_frame = 0
    end_frame = 0
    peak_conf = 0.0
    hits = 0

    for frame_idx, flag, conf in timeline_flags:
        if flag:
            if not in_event:
                in_event = True
                start_frame = frame_idx
                end_frame = frame_idx
                peak_conf = conf
                hits = 1
            else:
                end_frame = frame_idx
                peak_conf = max(peak_conf, conf)
                hits += 1
        else:
            if in_event:
                events.append({
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "start_sec": round(start_frame / fps, 2),
                    "end_sec": round(end_frame / fps, 2),
                    "duration_sec": round((end_frame - start_frame) / fps, 2),
                    "sampled_steps": hits,
                    "max_conf": round(peak_conf, 4),
                })
                in_event = False

    if in_event:
        events.append({
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_sec": round(start_frame / fps, 2),
            "end_sec": round(end_frame / fps, 2),
            "duration_sec": round((end_frame - start_frame) / fps, 2),
            "sampled_steps": hits,
            "max_conf": round(peak_conf, 4),
        })
    return events


def process_video(video_path: Path, model: YOLO, args, out_video_dir: Path = None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps

    writer = None
    out_mp4 = None
    if out_video_dir is not None:
        out_video_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_video_dir / f"pred_{video_path.stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_mp4), fourcc, fps / args.stride, (width, height))

    window_buf = deque(maxlen=args.window)
    raw_timeline = []
    alarm_timeline = []
    sampled_count = 0
    raw_positive_steps = 0
    alarm_positive_steps = 0

    t0 = time.time()
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % args.stride == 0:
            sampled_count += 1
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=0, verbose=False)[0]
            boxes = res.boxes
            confs = [float(b.conf[0]) for b in boxes] if boxes is not None and len(boxes) > 0 else []
            raw_fight = len(confs) > 0
            max_conf = max(confs) if confs else 0.0

            window_buf.append(1 if raw_fight else 0)
            votes = sum(window_buf)
            alarm_active = votes >= args.min_votes

            if raw_fight:
                raw_positive_steps += 1
            if alarm_active:
                alarm_positive_steps += 1

            raw_timeline.append((frame_idx, raw_fight, max_conf))
            alarm_timeline.append((frame_idx, alarm_active, max_conf))

            if writer is not None:
                vis = frame.copy()
                if boxes is not None:
                    for b in boxes:
                        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                        c = float(b.conf[0])
                        color = (0, 0, 255) if alarm_active else (0, 165, 255)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
                        cv2.putText(
                            vis,
                            f"fight {c:.2f}",
                            (x1, max(25, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            color,
                            2,
                        )
                status_text = (
                    f"ALARM: FIGHT! (votes {votes}/{len(window_buf)})"
                    if alarm_active
                    else f"NORMAL (votes {votes}/{len(window_buf)})"
                )
                banner_color = (0, 0, 220) if alarm_active else (0, 160, 0)
                cv2.rectangle(vis, (12, 12), (520, 56), banner_color, -1)
                cv2.putText(vis, status_text, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                writer.write(vis)

        frame_idx += 1

    elapsed = time.time() - t0
    cap.release()
    if writer is not None:
        writer.release()

    raw_events = extract_segments(raw_timeline, fps)
    alarm_events = extract_segments(alarm_timeline, fps)

    # Check walking window specifically (frames 1100..1350 -> ~36.7s..45.0s) if applicable
    walking_window_raw = [
        (f, round(f / fps, 2), round(c, 4))
        for f, flag, c in raw_timeline
        if 1100 <= f <= 1350 and flag
    ]
    walking_window_alarm = [
        (f, round(f / fps, 2), round(c, 4))
        for f, flag, c in alarm_timeline
        if 1100 <= f <= 1350 and flag
    ]

    summary = {
        "video": video_path.name,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "duration_sec": round(duration_sec, 2),
        "sampled_frames": sampled_count,
        "processing_time_sec": round(elapsed, 2),
        "effective_fps": round(sampled_count / elapsed, 2) if elapsed > 0 else 0.0,
        "raw_positive_frames": raw_positive_steps,
        "alarm_positive_frames": alarm_positive_steps,
        "raw_event_count": len(raw_events),
        "alarm_event_count": len(alarm_events),
        "raw_events": raw_events,
        "alarm_events": alarm_events,
        "frames_1100_1350_raw_hits": walking_window_raw,
        "frames_1100_1350_alarm_hits": walking_window_alarm,
        "annotated_video": str(out_mp4) if out_mp4 else None,
    }

    print("=" * 70)
    print(f"VIDEO: {video_path.name} ({total_frames} frames, {fps:.1f} FPS, {duration_sec:.1f}s)")
    print(f"  Sampled: {sampled_count} frames (stride={args.stride}) in {elapsed:.2f}s ({summary['effective_fps']} eff. FPS)")
    print(f"  Raw frame triggers (conf>={args.conf}): {raw_positive_steps} frames -> {len(raw_events)} raw bursts")
    print(f"  Temporal ALARM triggers ({args.min_votes}/{args.window}): {alarm_positive_steps} frames -> {len(alarm_events)} events")
    for idx, ev in enumerate(alarm_events, 1):
        print(
            f"    [ALARM #{idx}] {ev['start_sec']:.2f}s -> {ev['end_sec']:.2f}s "
            f"(dur={ev['duration_sec']:.2f}s, frames {ev['start_frame']}..{ev['end_frame']}, max_conf={ev['max_conf']:.2f})"
        )
    if walking_window_raw or walking_window_alarm:
        print(f"  Frames 1100-1350 check: raw_hits={len(walking_window_raw)}, alarm_hits={len(walking_window_alarm)}")

    return summary


def main():
    args = parse_args()
    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = ROOT / weights_path
    if not weights_path.is_file():
        raise SystemExit(f"Weights not found: {weights_path}")

    videos = collect_videos(args.source)
    model = YOLO(str(weights_path))
    out_video_dir = (ROOT / args.save_video) if args.save_video else None

    results = []
    for vid in videos:
        results.append(process_video(vid, model, args, out_video_dir))

    if args.save_json:
        json_path = Path(args.save_json)
        if not json_path.is_absolute():
            json_path = ROOT / json_path
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "weights": str(weights_path),
                "conf": args.conf,
                "window": args.window,
                "min_votes": args.min_votes,
                "stride": args.stride,
                "imgsz": args.imgsz,
            },
            "videos": results,
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[OK] Saved video evaluation JSON to: {json_path}")


if __name__ == "__main__":
    main()
