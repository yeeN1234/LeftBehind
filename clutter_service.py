"""LeftBehind 場域雜物偵測服務。

    python clutter_service.py                 # 開 http://127.0.0.1:8090
    python clutter_service.py --host 0.0.0.0  # 讓區網其他電腦也能看

設定與資料都存在 data/：cameras.json（含 RTSP 帳密，勿外流）、各攝影機的基準與範圍、告警事件。
"""
import argparse
import json
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response

import clutter_core as core

ROOT = Path(__file__).resolve().parent
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip() if (ROOT / "VERSION").exists() else "dev"
DATA = ROOT / "data"
EVENT_DIR = DATA / "events"
CONFIG = DATA / "cameras.json"
EVENTS_LOG = DATA / "events.jsonl"

DEFAULTS = {
    "enabled": True,      # 是否偵測
    "threshold": 0.3,     # 異常分數門檻
    "dwell": 60.0,        # 停留幾秒才告警
    "min_patches": 2,     # 最小區塊格數
    "interval": 1.0,      # 每幾秒算一次
    "width": 952,         # 運算寬度（越大越能抓小東西，也越慢）
    "movers": True,       # 排除人車
    "bank_max": 60,       # 基準最多保留幾張
}
EDITABLE = set(DEFAULTS) | {"name", "url"}

EXT = None
MOV = None
CAMS = {}
CAMS_LOCK = threading.Lock()
EVENTS = {}  # id -> event，保留最近的
EVENTS_LOCK = threading.Lock()


def mask_url(url):
    return re.sub(r"//([^:/@]+):([^@]*)@", r"//\1:***@", url)


def now_str(ts=None):
    return datetime.fromtimestamp(ts or time.time()).strftime("%Y-%m-%d %H:%M:%S")


def save_config():
    with CAMS_LOCK:
        data = [c.cfg for c in CAMS.values()]
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(CONFIG)


def log_event(ev):
    with EVENTS_LOCK:
        EVENTS[ev["id"]] = ev
        if len(EVENTS) > 1000:
            for k in sorted(EVENTS, key=lambda k: EVENTS[k]["start"])[:len(EVENTS) - 1000]:
                EVENTS.pop(k)
        with EVENTS_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


class Camera:
    def __init__(self, cfg):
        self.cfg = {**DEFAULTS, **cfg}
        self.id = self.cfg["id"]
        self.dir = DATA / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.live = core.Live(self.cfg["url"])
        self.lock = threading.Lock()
        self.bank = self.noise = None
        self.bank_width = None
        self.polygon = None
        self.detector = None
        self.overlay = None          # 最新一張偵測結果 JPEG
        self.last_ts = 0.0           # 最後處理的影格時間
        self.last_proc = 0.0
        self.proc_ms = 0
        self.peak = 0.0
        self.pending = 0
        self.active = []             # 進行中的告警事件
        self.job = None              # 建立基準的進度
        self.error = ""
        self.load_roi()
        self.load_bank()

    # ----- 檔案 -----
    def load_roi(self):
        p = self.dir / "roi.json"
        self.polygon = None
        if p.exists():
            pts = json.loads(p.read_text(encoding="utf-8")).get("polygon") or []
            if len(pts) >= 3:
                self.polygon = np.array(pts, np.int32)

    def load_bank(self):
        p = self.dir / "bank.npz"
        if p.exists():
            d = np.load(p)
            self.set_bank(torch.from_numpy(d["feats"].astype(np.float32)).to(core.DEVICE),
                          torch.from_numpy(d["noise"].astype(np.float32)).to(core.DEVICE), int(d["width"]))

    def set_bank(self, bank, noise, width):
        with self.lock:
            self.bank, self.noise, self.bank_width = bank, noise, width
            self.rebuild()

    def rebuild(self):
        """參數、範圍或基準改變時重建判定狀態（停留計時歸零）。"""
        if self.bank is None or self.bank_width != self.cfg["width"]:
            self.detector = None
            return
        self.detector = core.Detector(self.bank, self.noise, self.polygon, float(self.cfg["threshold"]),
                                      float(self.cfg["dwell"]), int(self.cfg["min_patches"]))
        self.close_all("設定或基準變更")

    def close_all(self, reason):
        for ev in self.active:
            ev.update(status="ended", end=time.time(), end_reason=reason)
            log_event(dict(ev))
        self.active = []

    # ----- 狀態 -----
    def state(self):
        frame, ts = self.live.latest()
        if self.bank is None:
            need = "尚未建立基準"
        elif self.bank_width != self.cfg["width"]:
            need = "運算寬度已變更，請重建基準"
        else:
            need = ""
        return {
            "id": self.id,
            "name": self.cfg["name"],
            "url": mask_url(self.cfg["url"]),
            **{k: self.cfg[k] for k in DEFAULTS},
            "connected": self.live.connected,
            "stream_error": self.live.error,
            "frame_size": [int(frame.shape[1]), int(frame.shape[0])] if frame is not None else None,
            "frame_age": round(time.time() - ts, 1) if ts else None,
            "bank_frames": int(self.bank.shape[0]) if self.bank is not None else 0,
            "roi": self.polygon.tolist() if self.polygon is not None else None,
            "needs": need,
            "detecting": bool(self.cfg["enabled"] and self.detector is not None and not self.job),
            "peak": round(self.peak, 3),
            "pending": self.pending,
            "alerts": len(self.active),
            "proc_ms": self.proc_ms,
            "job": self.job,
            "error": self.error,
        }

    def due(self):
        return (self.cfg["enabled"] and self.detector is not None and not self.job
                and time.time() - self.last_proc >= float(self.cfg["interval"]))

    # ----- 偵測 -----
    def process(self):
        frame, ts = self.live.latest()
        if frame is None or ts <= self.last_ts:
            return False
        self.last_ts, self.last_proc = ts, time.time()
        t0 = time.time()
        with self.lock:
            det = self.detector
            if det is None:
                return False
            with core.GPU_LOCK:
                feats = EXT(frame, self.bank_width)
                if feats.shape[:2] != det.bank.shape[1:3]:
                    self.error = "畫面比例和基準不同（攝影機解析度變了？），請重建基準"
                    return False
                boxes = MOV(frame) if (self.cfg["movers"] and MOV) else []
                view, alerts, pending, peak = det.step(frame, ts, feats, boxes)
            self.error = ""
            self.peak, self.pending = peak, len(pending)
            self.update_events(alerts, view, ts)
            self.overlay = core.jpeg(view, 80, 1280)
        self.proc_ms = int((time.time() - t0) * 1000)
        return True

    def update_events(self, alerts, view, ts):
        for box, seconds in alerts:
            match = max(self.active, key=lambda e: iou(e["box"], box), default=None)
            if match and iou(match["box"], box) > 0.1:
                match["box"], match["last_seen"] = list(box), ts
                continue
            ev = {
                "id": uuid.uuid4().hex[:12],
                "camera": self.id,
                "camera_name": self.cfg["name"],
                "start": ts - seconds,        # 東西第一次被看到的時間
                "alert": ts,                  # 滿足停留時間、發出告警的時間
                "end": None,
                "status": "active",
                "box": list(box),
                "last_seen": ts,
            }
            core.imwrite(EVENT_DIR / f"{ev['id']}.jpg", view, 80)
            self.active.append(ev)
            log_event(dict(ev))
            print(f"[告警] {now_str(ts)} {self.cfg['name']} 位置 {list(box)}，已停留 {seconds:.0f} 秒", flush=True)
        still = []
        for ev in self.active:
            if ts - ev["last_seen"] > 5:
                ev.update(status="ended", end=ts, end_reason="物體已移走")
                log_event(dict(ev))
                print(f"[解除] {now_str(ts)} {self.cfg['name']} 位置 {ev['box']}", flush=True)
            else:
                still.append(ev)
        self.active = still

    # ----- 基準 -----
    def start_baseline(self, mode, frames, interval):
        if self.job:
            raise HTTPException(409, "正在建立基準")
        if mode == "append" and (self.bank is None or self.bank_width != self.cfg["width"]):
            mode = "reset"
        self.job = {"mode": mode, "done": 0, "total": frames, "skipped": 0, "message": "擷取正常畫面中"}
        threading.Thread(target=self._baseline, args=(mode, frames, interval), daemon=True).start()

    def _baseline(self, mode, frames, interval):
        try:
            width, feats, last_ts, deadline = int(self.cfg["width"]), [], 0.0, time.time() + 30 + frames * interval * 6
            while len(feats) < frames:
                if time.time() > deadline:
                    raise RuntimeError("逾時：拿不到畫面，或範圍內一直有人車")
                frame, ts = self.live.latest()
                if frame is None or ts <= last_ts:
                    time.sleep(0.2)
                    continue
                last_ts = ts
                with core.GPU_LOCK:
                    # 範圍內有人車的畫面不收：不然人會被當成「正常」，那個位置就變得不敏感
                    if MOV and self.cfg["movers"] and self.polygon is not None:
                        if any(core.foot_in_polygon(b, self.polygon) for b in MOV(frame)):
                            self.job["skipped"] += 1
                            self.job["message"] = "範圍內有人車，等他們離開"
                            time.sleep(0.5)
                            continue
                    feats.append(EXT(frame, width))
                if len(feats) == 1:
                    core.imwrite(self.dir / "baseline.jpg", frame)
                self.job.update(done=len(feats), message="擷取正常畫面中")
                time.sleep(interval)
            bank = torch.stack(feats)
            if mode == "append" and self.bank is not None and self.bank.shape[1:] == bank.shape[1:]:
                bank = torch.cat([self.bank, bank])
            bank = bank[-int(self.cfg["bank_max"]):]
            self.job["message"] = "計算正常變動範圍"
            with core.GPU_LOCK:
                noise = core.noise_floor(bank)
            np.savez_compressed(self.dir / "bank.npz", feats=bank.cpu().numpy().astype(np.float16),
                                noise=noise.cpu().numpy(), width=width)
            self.set_bank(bank, noise, width)
            print(f"[基準] {self.cfg['name']}：共 {bank.shape[0]} 張正常畫面", flush=True)
        except Exception as e:
            self.error = f"建立基準失敗：{e}"
            print(f"[基準] {self.cfg['name']} 失敗：{e}", flush=True)
        finally:
            self.job = None

    def stop(self):
        self.live.stop()


def worker():
    """單一執行緒輪流處理各攝影機，避免 GPU 搶用。"""
    while True:
        busy = False
        with CAMS_LOCK:
            cams = list(CAMS.values())
        for cam in cams:
            if cam.due():
                try:
                    busy |= cam.process()
                except Exception as e:
                    cam.error = f"偵測錯誤：{type(e).__name__}: {e}"
                    print(f"[錯誤] {cam.cfg['name']}：{cam.error}", flush=True)
        if not busy:
            time.sleep(0.05)


# ---------- API ----------

app = FastAPI(title="LeftBehind 場域雜物偵測", version=VERSION)


def get_cam(cid):
    cam = CAMS.get(cid)
    if not cam:
        raise HTTPException(404, "找不到攝影機")
    return cam


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/info")
def info():
    return {"name": "LeftBehind", "version": VERSION}


@app.get("/api/cameras")
def list_cameras():
    with CAMS_LOCK:
        return [c.state() for c in CAMS.values()]


@app.post("/api/cameras")
def add_camera(body: dict = Body(...)):
    url = (body.get("url") or "").strip()
    if not url.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")) and not Path(url).exists():
        raise HTTPException(400, "請填 RTSP 網址")
    cfg = {"id": uuid.uuid4().hex[:8], "name": (body.get("name") or "").strip() or url.split("@")[-1], "url": url}
    cam = Camera(cfg)
    with CAMS_LOCK:
        CAMS[cam.id] = cam
    save_config()
    return cam.state()


@app.patch("/api/cameras/{cid}")
def update_camera(cid: str, body: dict = Body(...)):
    cam = get_cam(cid)
    changed = {}
    for k, v in body.items():
        if k not in EDITABLE or v is None:
            continue
        if k == "url" and ("***" in v or not v.strip()):
            continue
        if k in DEFAULTS:
            v = type(DEFAULTS[k])(v)
        if cam.cfg.get(k) != v:
            changed[k] = v
    if "url" in changed:
        cam.live.stop()
        cam.live = core.Live(changed["url"])
    with cam.lock:
        cam.cfg.update(changed)
        if set(changed) & {"threshold", "dwell", "min_patches", "width"}:
            cam.rebuild()
    save_config()
    return cam.state()


@app.delete("/api/cameras/{cid}")
def delete_camera(cid: str):
    cam = get_cam(cid)
    with CAMS_LOCK:
        CAMS.pop(cid, None)
    cam.stop()
    save_config()
    return {"ok": True}


@app.get("/api/cameras/{cid}/frame.jpg")
def frame(cid: str, overlay: int = 1):
    cam = get_cam(cid)
    if overlay and cam.overlay and cam.detector is not None:
        data = cam.overlay
    else:
        img, _ = cam.live.latest()
        if img is None:
            raise HTTPException(503, "尚未收到畫面")
        data = core.jpeg(img, 85)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.put("/api/cameras/{cid}/roi")
def set_roi(cid: str, body: dict = Body(...)):
    cam = get_cam(cid)
    pts = body.get("polygon") or []
    if pts and len(pts) < 3:
        raise HTTPException(400, "範圍至少需要 3 個點")
    (cam.dir / "roi.json").write_text(json.dumps({"polygon": [[int(x), int(y)] for x, y in pts]}), encoding="utf-8")
    with cam.lock:
        cam.load_roi()
        cam.rebuild()
    return cam.state()


@app.post("/api/cameras/{cid}/baseline")
def baseline(cid: str, body: dict = Body(default={})):
    cam = get_cam(cid)
    mode = body.get("mode", "reset")
    frames = int(body.get("frames", 10 if mode == "reset" else 3))
    interval = float(body.get("interval", 2.0 if mode == "reset" else 1.0))
    cam.start_baseline(mode, max(1, min(frames, 60)), max(0.2, interval))
    return cam.state()


@app.get("/api/events")
def events(camera: str = "", limit: int = 100):
    with EVENTS_LOCK:
        items = [e for e in EVENTS.values() if not camera or e["camera"] == camera]
    items.sort(key=lambda e: e["alert"], reverse=True)
    return items[:limit]


@app.get("/api/events/{eid}.jpg")
def event_image(eid: str):
    p = EVENT_DIR / f"{eid}.jpg"
    if not re.fullmatch(r"[0-9a-f]{12}", eid) or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


# ---------- 啟動 ----------

def load_state():
    DATA.mkdir(exist_ok=True)
    EVENT_DIR.mkdir(exist_ok=True)
    if CONFIG.exists():
        for cfg in json.loads(CONFIG.read_text(encoding="utf-8")):
            cam = Camera(cfg)
            CAMS[cam.id] = cam
    if EVENTS_LOG.exists():
        for line in EVENTS_LOG.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("status") == "active":  # 上次關閉時還在進行的事件，視為已結束
                ev.update(status="ended", end_reason="服務重啟")
            EVENTS[ev["id"]] = ev
        for k in sorted(EVENTS, key=lambda k: EVENTS[k]["start"])[:-1000]:
            EVENTS.pop(k)


def main():
    global EXT, MOV
    ap = argparse.ArgumentParser(description="場域雜物偵測服務")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--no-movers", action="store_true", help="不載入人車偵測模型")
    args = ap.parse_args()

    print(f"[啟動] LeftBehind {VERSION}；載入特徵模型（{core.DEVICE}）", flush=True)
    EXT = core.Extractor()
    if not args.no_movers:
        try:
            print("[啟動] 載入人車偵測模型", flush=True)
            MOV = core.Movers()
        except Exception as e:
            print(f"[啟動] 人車偵測模型載入失敗（{type(e).__name__}: {e}），改為不排除人車", flush=True)
    load_state()
    threading.Thread(target=worker, daemon=True).start()
    print(f"[啟動] 共 {len(CAMS)} 支攝影機；請開 http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}",
          flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
