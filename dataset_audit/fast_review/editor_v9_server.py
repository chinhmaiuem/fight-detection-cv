"""Local viewer & annotation editor for the packaged dataset_v9_cross_scene (train/valid/test).

Runs on http://127.0.0.1:8766/ (leaves packs_by_video/ backup completely untouched).
Every save writes directly to D:/CV/dataset_v9_cross_scene/{split}/labels/<stem>.txt.
"""
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import secrets
import sqlite3
import sys
import threading
import time
import urllib.request
import webbrowser

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DS_DIR = ROOT / "dataset_v9_cross_scene"
DB = HERE / "review_v9.sqlite3"
TOKEN = secrets.token_urlsafe(32)
PORT = 8766

SAVE_LOCK = threading.Lock()
ROWS = []
FILES = {}
LABEL_FILES = {}


def init_db(path=DB):
    with closing(sqlite3.connect(path)) as con, con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS edits "
            "(id TEXT PRIMARY KEY, coords TEXT NOT NULL, reviewed INTEGER NOT NULL, base TEXT NOT NULL, updated TEXT NOT NULL)"
        )


def parse_yolo(label_path: Path):
    raw = label_path.read_bytes()
    coords = []
    for line in raw.decode("utf-8-sig").splitlines():
        if line.strip():
            vals = list(map(float, line.split()))
            if len(vals) != 5 or int(vals[0]) != 0:
                raise ValueError(f"Unsupported label format: {label_path}")
            coords.append(vals[1:])
    return coords, hashlib.sha256(raw).hexdigest()


def load_rows():
    manifest_csv = DS_DIR / "manifest.csv"
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Không tìm thấy {manifest_csv}. Hãy chạy build_dataset_v9.py trước.")

    FILES.clear()
    LABEL_FILES.clear()
    rows = []

    with manifest_csv.open(encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            split = rec["split"]
            image_name = rec["image"]
            stem = Path(image_name).stem
            img_path = DS_DIR / split / "images" / image_name
            lbl_path = DS_DIR / split / "labels" / f"{stem}.txt"
            if not img_path.is_file() or not lbl_path.is_file():
                continue
            coords, base_hash = parse_yolo(lbl_path)
            local_id = len(rows)
            rows.append(
                {
                    "localId": local_id,
                    "id": f"{split}/{image_name}",
                    "split": split,
                    "source_group": rec["source_group"],
                    "pack": rec["pack"],
                    "image": image_name,
                    "coords": coords,
                    "count": len(coords),
                    "base": base_hash,
                    "url": f"/image/{local_id}",
                }
            )
            FILES[local_id] = img_path
            LABEL_FILES[local_id] = lbl_path
    return rows


def validate_coords(coords):
    if not isinstance(coords, list) or len(coords) > 100:
        raise ValueError("Danh sách box không hợp lệ")
    for b in coords:
        if (
            not isinstance(b, list)
            or len(b) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in b)
        ):
            raise ValueError("Tọa độ box không hợp lệ")
        x, y, w, h = b
        if min(w, h) <= 0 or min(x - w / 2, y - h / 2) < -1e-6 or max(x + w / 2, y + h / 2) > 1 + 1e-6:
            raise ValueError("Box phải nằm trong ảnh và có kích thước > 0")


def yolo_text(coords):
    return "".join("0 " + " ".join(f"{v:.8f}" for v in b) + "\n" for b in coords)


def save_edit_and_write(row, coords, reviewed, path=DB):
    validate_coords(coords)
    lbl_path = LABEL_FILES[row["localId"]]
    new_raw = yolo_text(coords).encode("utf-8")
    new_base = hashlib.sha256(new_raw).hexdigest()

    tmp_path = lbl_path.with_suffix(".txt.tmp")
    tmp_path.write_bytes(new_raw)
    tmp_path.replace(lbl_path)
    for cf in (DS_DIR / row["split"]).glob("*.cache"):
        cf.unlink(missing_ok=True)

    with closing(sqlite3.connect(path)) as con, con:
        con.execute(
            "INSERT OR REPLACE INTO edits VALUES (?,?,?,?,?)",
            (row["id"], json.dumps(coords), int(reviewed), new_base, time.strftime("%Y-%m-%d %H:%M:%S")),
        )

    row["coords"] = coords
    row["count"] = len(coords)
    row["base"] = new_base
    return new_base


def read_edits(path=DB):
    active_ids = {r["id"] for r in ROWS}
    with closing(sqlite3.connect(path)) as con:
        return {
            i: {"coords": json.loads(c), "reviewed": bool(r), "base": b, "updated": u}
            for i, c, r, b, u in con.execute("SELECT * FROM edits")
            if i in active_ids
        }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, content, kind="application/json", code=200):
        if not isinstance(content, bytes):
            content = (
                json.dumps(content, ensure_ascii=False) if kind == "application/json" else content
            ).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith("text/") else ""))
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def allowed(self):
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def do_GET(self):
        if not self.allowed():
            return self.send({"error": "Invalid host"}, code=403)
        if self.path in ("/", "/editor_v9.html"):
            return self.send(
                (HERE / "editor_v9.html").read_text(encoding="utf-8").replace("__TOKEN__", TOKEN),
                "text/html",
            )
        if self.path == "/api/data":
            return self.send({"rows": ROWS, "edits": read_edits()})
        if self.path == "/health":
            return self.send({"app": "fight-v9-inspector", "rows": len(ROWS)})
        if self.path.startswith("/image/"):
            try:
                p = FILES[int(self.path.split("/")[-1])]
                mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                return self.send(p.read_bytes(), mime)
            except (KeyError, ValueError, OSError):
                return self.send({"error": "Không đọc được ảnh"}, code=404)
        return self.send({"error": "Not found"}, code=404)

    def do_POST(self):
        origin = self.headers.get("Origin")
        same_origin = origin in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}")
        supplied = self.headers.get("X-Review-Token", "")
        if not self.allowed() or not (
            supplied == TOKEN or (same_origin and re.fullmatch(r"[A-Za-z0-9_-]{40,60}", supplied))
        ):
            return self.send({"error": "Mở lại trang để kết nối phiên hiện tại"}, code=403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 100000 or length <= 0:
                raise ValueError("Yêu cầu không hợp lệ")
            data = json.loads(self.rfile.read(length))
            if self.path == "/api/save":
                with SAVE_LOCK:
                    row = next((r for r in ROWS if r["id"] == data["id"]), None)
                    if row is None or data["base"] != row["base"]:
                        raise ValueError("Ảnh hoặc nhãn đã thay đổi. Hãy tải lại trang (F5).")
                    lbl_path = LABEL_FILES[row["localId"]]
                    if hashlib.sha256(lbl_path.read_bytes()).hexdigest() != row["base"]:
                        raise ValueError("File nhãn trên đĩa đã đổi bên ngoài. Hãy F5.")
                    new_base = save_edit_and_write(row, data["coords"], data["reviewed"] is True)
                return self.send({"ok": True, "base": new_base, "count": len(data["coords"])})
            return self.send({"error": "Not found"}, code=404)
        except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as e:
            return self.send({"error": str(e)}, code=400)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1) as res:
            if json.load(res).get("app") == "fight-v9-inspector":
                if "--no-browser" not in sys.argv:
                    webbrowser.open(f"http://127.0.0.1:{PORT}")
                sys.exit(0)
    except (OSError, ValueError):
        pass

    init_db()
    ROWS = load_rows()
    ThreadingHTTPServer.allow_reuse_address = False
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    print(f"V9 Inspector ready: http://127.0.0.1:{PORT} ({len(ROWS)} images)", flush=True)
    server.serve_forever()
