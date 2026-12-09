"""LeftBehind 早期的命令列原型（服務不需要它，保留作為單機測試工具）。

只需要「正常畫面」：用 DINOv2 抽出每個小格的特徵，和正常畫面的特徵庫比對，
差異大、不是人車、且在同一位置停留夠久的區塊，就視為被放下的東西。

    python clutter_proto.py ref --source <來源> --bank bank.npz      # 建立/追加正常基準
    python clutter_proto.py roi --source <來源> --roi roi.json       # 用滑鼠圈範圍
    python clutter_proto.py run --source <來源> --bank bank.npz --roi roi.json --out out

<來源> 可以是 RTSP 網址、影片檔、圖片資料夾或單張圖片。
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PATCH = 14
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- 影像讀寫（支援中文路徑） ----------

def imread(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))


# ---------- 影像來源 ----------

class Live:
    """持續讀取串流，只保留最新一幀，斷線自動重連。"""

    def __init__(self, url):
        self.url, self.frame, self.lock = url, None, threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                with self.lock:
                    self.frame = frame
            cap.release()
            print("[來源] 串流中斷，2 秒後重連", flush=True)
            time.sleep(2)

    def latest(self):
        with self.lock:
            frame, self.frame = self.frame, None
        return frame


def frames(source, interval):
    """產生 (秒, BGR 影像)。檔案來源用影片時間，串流用實際時間。"""
    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        for i, f in enumerate(files):
            yield i * interval, imread(f)
    elif p.is_file() and p.suffix.lower() in IMAGE_EXT:
        yield 0.0, imread(p)
    elif p.is_file():
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step, i = max(1, round(fps * interval)), 0
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield i / fps, frame
            i += 1
        cap.release()
    else:
        live, start, waited = Live(source), time.time(), 0.0
        while True:
            frame = live.latest()
            if frame is None:
                time.sleep(0.2)
                waited += 0.2
                if waited > 15:
                    sys.exit("[來源] 15 秒內沒有收到畫面，請確認網址、帳密與網路")
                continue
            waited = 0.0
            yield time.time() - start, frame
            time.sleep(interval)


# ---------- 特徵與比對 ----------

class Extractor:
    def __init__(self, width):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(DEVICE).eval()
        self.gw = width // PATCH
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(3, 1, 1)

    @torch.no_grad()
    def __call__(self, bgr):
        """回傳 (gh, gw, C) 的單位向量特徵，每格對應畫面上一小塊。"""
        h, w = bgr.shape[:2]
        gh = max(1, round(self.gw * h / w))
        img = cv2.resize(bgr, (self.gw * PATCH, gh * PATCH), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img[:, :, ::-1].copy()).to(DEVICE).permute(2, 0, 1).float() / 255
        tokens = self.model(pixel_values=((x - self.mean) / self.std)[None]).last_hidden_state[0, 1:]
        return F.normalize(tokens, dim=-1).reshape(gh, self.gw, -1)


def distance(cur, bank, radius=1):
    """每格與基準庫的最小餘弦距離；容許鄰近 radius 格的位移以抵抗輕微晃動。"""
    gh, gw, _ = cur.shape
    padded = F.pad(bank.permute(0, 3, 1, 2), (radius,) * 4, mode="replicate")
    best = torch.full((gh, gw), -1.0, device=cur.device)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            sim = torch.einsum("hwc,nchw->nhw", cur, padded[:, :, dy:dy + gh, dx:dx + gw])
            best = torch.maximum(best, sim.max(0).values)
    return 1 - best


def noise_floor(bank):
    """基準畫面彼此之間的差異：正常情況下本來就會變的地方（例如時間戳）。"""
    n = bank.shape[0]
    if n < 2:
        return torch.zeros(bank.shape[1:3], device=bank.device)
    rest = lambda i: torch.cat([bank[:i], bank[i + 1:]])
    return torch.stack([distance(bank[i], rest(i)) for i in range(n)]).max(0).values


def load_bank(path):
    data = np.load(path)
    return torch.from_numpy(data["feats"].astype(np.float32)).to(DEVICE), int(data["width"])


# ---------- 人車排除 ----------

class Movers:
    LABELS = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}

    def __init__(self, name):
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        self.proc = AutoImageProcessor.from_pretrained(name, local_files_only=True)
        self.model = AutoModelForObjectDetection.from_pretrained(name, local_files_only=True).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        inputs = self.proc(images=bgr[:, :, ::-1].copy(), return_tensors="pt").to(DEVICE)
        result = self.proc.post_process_object_detection(
            self.model(**inputs), target_sizes=[(h, w)], threshold=0.4)[0]
        boxes = []
        for label, box in zip(result["labels"].tolist(), result["boxes"].tolist()):
            if self.model.config.id2label[label] in self.LABELS:
                x0, y0, x1, y1 = box
                mx, my = (x1 - x0) * 0.08, (y1 - y0) * 0.08  # 稍微放大，蓋住影子與邊緣
                boxes.append((max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)))
        return boxes


# ---------- 指令 ----------

def cmd_ref(args):
    ext = Extractor(args.width)
    feats, last = [], None
    for _, frame in frames(args.source, args.interval):
        feats.append(ext(frame))
        last = frame
        print(f"[基準] 已取 {len(feats)}/{args.frames} 張", flush=True)
        if len(feats) >= args.frames:
            break
    if not feats:
        sys.exit("[基準] 沒有取得任何畫面")
    bank = torch.stack(feats)
    if args.append and Path(args.bank).exists():
        old, width = load_bank(args.bank)
        if width != args.width or old.shape[1:3] != bank.shape[1:3]:
            sys.exit("[基準] 既有基準的解析度不同，無法追加")
        bank = torch.cat([old, bank])
    np.savez_compressed(args.bank, feats=bank.cpu().numpy().astype(np.float16),
                        noise=noise_floor(bank).cpu().numpy(), width=args.width)
    imwrite(Path(args.bank).with_suffix(".jpg"), last)
    print(f"[基準] 共 {bank.shape[0]} 張正常畫面，格數 {bank.shape[2]}x{bank.shape[1]} -> {args.bank}")


def cmd_roi(args):
    _, frame = next(frames(args.source, 1.0))
    if args.points:
        points = [[int(v) for v in p.split(",")] for p in args.points.split(";")]
    else:
        points, win = [], "ROI: left=add  right=undo  Enter=save  Esc=cancel"

        def on_mouse(event, x, y, *_):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append([x, y])
            elif event == cv2.EVENT_RBUTTONDOWN and points:
                points.pop()

        cv2.namedWindow(win)
        cv2.setMouseCallback(win, on_mouse)
        while True:
            view = frame.copy()
            if points:
                cv2.polylines(view, [np.array(points)], len(points) > 2, (0, 255, 255), 2)
                for p in points:
                    cv2.circle(view, tuple(p), 4, (0, 255, 255), -1)
            cv2.imshow(win, view)
            key = cv2.waitKey(30)
            if key == 13:
                break
            if key == 27:
                sys.exit("[範圍] 已取消")
        cv2.destroyAllWindows()
    if len(points) < 3:
        sys.exit("[範圍] 至少需要 3 個點")
    Path(args.roi).write_text(json.dumps({"polygon": points}), encoding="utf-8")
    print(f"[範圍] {len(points)} 個點 -> {args.roi}")


def cmd_run(args):
    bank, width = load_bank(args.bank)
    noise = torch.from_numpy(np.load(args.bank)["noise"]).to(DEVICE)
    ext = Extractor(width)
    movers = None
    if not args.no_movers:
        try:
            movers = Movers(args.mover_model)
        except Exception as e:  # 模型不在本機時仍可繼續，只是不排除人車
            print(f"[人車] 無法載入 {args.mover_model}（{type(e).__name__}），本次不排除人車", flush=True)
    polygon = None
    if args.roi:
        polygon = np.array(json.loads(Path(args.roi).read_text(encoding="utf-8"))["polygon"], np.int32)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gh, gw = bank.shape[1:3]
    persist = np.zeros((gh, gw), np.float32)  # 每格已連續異常的秒數
    last_t, last_alerts = None, 0
    for t, frame in frames(args.source, args.interval):
        h, w = frame.shape[:2]
        sx, sy = w / gw, h / gh
        score = (distance(ext(frame), bank) - noise).clamp(min=0).cpu().numpy()
        anomalous = score > args.threshold

        mover_boxes = movers(frame) if movers else []
        moving = np.zeros((gh, gw), bool)
        for x0, y0, x1, y1 in mover_boxes:
            moving[int(y0 / sy):int(np.ceil(y1 / sy)), int(x0 / sx):int(np.ceil(x1 / sx))] = True

        dt = 0.0 if last_t is None else t - last_t
        last_t = t
        candidate = anomalous & ~moving
        cleared = ~anomalous & ~moving
        persist[candidate] += dt
        persist[cleared] = np.maximum(persist[cleared] - 2 * dt, 0)
        held = candidate | (moving & (persist > 0))  # 被人車遮住時維持原狀態

        # 連通區塊；以底邊中點（接觸地面處）判斷是否落在範圍內
        n, labels, stats, _ = cv2.connectedComponentsWithStats(held.astype(np.uint8), connectivity=8)
        pending, alerts = [], []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < args.min_patches:
                continue
            box = (int(x * sx), int(y * sy), int((x + bw) * sx), int((y + bh) * sy))
            foot = ((box[0] + box[2]) / 2, box[3] - sy / 2)
            if polygon is not None and cv2.pointPolygonTest(polygon, foot, False) < 0:
                continue
            seconds = float(np.median(persist[labels == i]))
            (alerts if seconds >= args.dwell else pending).append((box, seconds))

        # 畫面輸出：熱圖 + 範圍 + 框
        heat = cv2.resize(score, (w, h), interpolation=cv2.INTER_CUBIC)
        level = np.clip(heat / (2 * args.threshold), 0, 1)
        color = cv2.applyColorMap((level * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = (level * 0.65)[..., None]
        view = (frame * (1 - alpha) + color * alpha).astype(np.uint8)
        if polygon is not None:
            cv2.polylines(view, [polygon], True, (0, 255, 255), 2)
        for x0, y0, x1, y1 in mover_boxes:
            cv2.rectangle(view, (int(x0), int(y0)), (int(x1), int(y1)), (255, 128, 0), 1)
        for (box, seconds), bgr, thick in [(a, (0, 0, 255), 3) for a in alerts] + \
                                          [(p, (0, 165, 255), 1) for p in pending]:
            cv2.rectangle(view, box[:2], box[2:], bgr, thick)
            cv2.putText(view, f"{seconds:.0f}s", (box[0], max(15, box[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr, 2)

        in_roi = score
        if polygon is not None:
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [polygon], 1)
            in_roi = score[cv2.resize(mask, (gw, gh), interpolation=cv2.INTER_NEAREST) > 0]
        peak = float(in_roi.max()) if in_roi.size else 0.0
        print(f"t={t:7.1f}s  範圍內最高分={peak:.3f}  人車={len(mover_boxes)}  "
              f"觀察中={len(pending)}  告警={len(alerts)}", flush=True)

        imwrite(out / "latest.jpg", view)
        if len(alerts) != last_alerts:
            imwrite(out / f"alert_t{t:08.1f}_n{len(alerts)}.jpg", view)
            last_alerts = len(alerts)
        if args.show:
            cv2.imshow("clutter", view)
            if cv2.waitKey(1) == 27:
                break
        if args.duration and t >= args.duration:
            break


def main():
    ap = argparse.ArgumentParser(description="場域雜物偵測原型")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ref", help="用正常畫面建立基準")
    p.add_argument("--source", required=True)
    p.add_argument("--bank", default="bank.npz")
    p.add_argument("--frames", type=int, default=10, help="取幾張正常畫面")
    p.add_argument("--interval", type=float, default=2.0, help="每張間隔秒數")
    p.add_argument("--width", type=int, default=952, help="運算寬度（越大越能抓小東西）")
    p.add_argument("--append", action="store_true", help="追加到既有基準（把目前狀態納入正常）")
    p.set_defaults(func=cmd_ref)

    p = sub.add_parser("roi", help="圈出要管的範圍")
    p.add_argument("--source", required=True)
    p.add_argument("--roi", default="roi.json")
    p.add_argument("--points", help='不開視窗，直接給座標："x,y;x,y;x,y"')
    p.set_defaults(func=cmd_roi)

    p = sub.add_parser("run", help="偵測")
    p.add_argument("--source", required=True)
    p.add_argument("--bank", default="bank.npz")
    p.add_argument("--roi")
    p.add_argument("--out", default="out")
    p.add_argument("--interval", type=float, default=1.0, help="每幾秒算一次")
    p.add_argument("--threshold", type=float, default=0.3, help="異常分數門檻")
    p.add_argument("--dwell", type=float, default=60.0, help="停留幾秒才告警")
    p.add_argument("--min-patches", type=int, default=2, help="最小區塊格數")
    p.add_argument("--mover-model", default="ustc-community/dfine-xlarge-obj2coco")
    p.add_argument("--no-movers", action="store_true", help="不做人車排除")
    p.add_argument("--show", action="store_true", help="開視窗即時顯示")
    p.add_argument("--duration", type=float, default=0, help="跑幾秒後結束（0 = 不停）")
    p.set_defaults(func=cmd_run)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
