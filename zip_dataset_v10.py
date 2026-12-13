"""Validate all live edits in dataset_v9_cross_scene and pack clean dataset_v10_cross_scene.zip for Colab."""

from pathlib import Path
import json
import re
import sys
import zipfile

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
DS_DIR = ROOT / "dataset_v9_cross_scene"
ZIP_PATH = ROOT / "dataset_v10_cross_scene.zip"


def validate_and_refresh():
    split_names = {}
    split_totals = {}
    for split in ("train", "valid", "test"):
        imgs = {p.stem for p in (DS_DIR / split / "images").iterdir() if p.is_file()}
        lbls = {p.stem: p for p in (DS_DIR / split / "labels").iterdir() if p.is_file()}
        assert imgs == set(lbls), f"Mismatch in {split}: {len(imgs)} imgs vs {len(lbls)} lbls"
        split_names[split] = imgs
        pos = empty = boxes = 0
        for lp in lbls.values():
            txt = lp.read_text(encoding="utf-8").strip()
            if not txt:
                empty += 1
            else:
                pos += 1
                for ln in txt.splitlines():
                    p = ln.split()
                    assert len(p) == 5 and p[0] == "0", f"Invalid label in {lp}: {ln}"
                    boxes += 1
        split_totals[split] = {
            "total": len(imgs),
            "positive": pos,
            "empty": empty,
            "empty_pct": round(100.0 * empty / len(imgs), 2),
            "total_boxes": boxes,
        }

    assert len(split_names["train"] & split_names["valid"]) == 0
    assert len(split_names["train"] & split_names["test"]) == 0
    assert len(split_names["valid"] & split_names["test"]) == 0

    tr_own = {re.match(r"^danhnhau[25][st]_([123])_", n).group(1) for n in split_names["train"] if n.startswith("danhnhau")}
    va_own = {re.match(r"^danhnhau[25][st]_([123])_", n).group(1) for n in split_names["valid"] if n.startswith("danhnhau")}
    assert tr_own == {"1", "2"} and va_own == {"3"}, f"Scene leak: tr={tr_own}, va={va_own}"

    sum_path = DS_DIR / "summary.json"
    summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else {}
    summary["splits_final_packed_v10"] = split_totals
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return split_totals


def main():
    print("[1/2] Validating all labels & zero cross-split leakage...", flush=True)
    splits = validate_and_refresh()
    for sp, st in splits.items():
        print(
            f"  {sp.upper():5s}: {st['total']:5d} imgs | fight={st['positive']:4d} | "
            f"empty={st['empty']:4d} ({st['empty_pct']:4.1f}%) | boxes={st['total_boxes']}",
            flush=True,
        )

    print(f"[2/2] Packing clean ZIP (ZIP_STORED, 0 duplicates): {ZIP_PATH}", flush=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    files_to_pack = []
    for rel in ("data.yaml", "summary.json", "manifest.csv"):
        p = DS_DIR / rel
        if p.is_file():
            files_to_pack.append((p, rel))

    for split in ("train", "valid", "test"):
        for sub in ("images", "labels"):
            for p in sorted((DS_DIR / split / sub).iterdir()):
                if p.is_file() and not p.name.endswith((".cache", ".tmp")):
                    files_to_pack.append((p, f"{split}/{sub}/{p.name}"))

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for i, (src, arcname) in enumerate(files_to_pack, 1):
            z.write(src, arcname)
            if i % 10000 == 0:
                print(f"  Packed {i}/{len(files_to_pack)} files...", flush=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        names = z.namelist()
        dups = len(names) - len(set(names))
    size_gb = ZIP_PATH.stat().st_size / (1024**3)
    print(f"\n[DONE] {ZIP_PATH} | size={size_gb:.2f} GB | entries={len(names)} | duplicates={dups}", flush=True)
    assert dups == 0


if __name__ == "__main__":
    main()
