"""雜物偵測核心：串流讀取、DINOv2 特徵比對、人車排除、停留判定。

原理：只用「正常畫面」當基準。每個小格的 DINOv2 特徵若和基準差很多、不是人車、
又在同一位置停留夠久，就視為被放下的東西。
"""
import os

os.environ.setdefault("USE_TF", "0")  # 不讓 transformers 順帶載入 TensorFlow（啟動快、少一堆訊息）
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PATCH = 14
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_LOCK = threading.Lock()  # 所有攝影機共用同一份模型，一次只讓一個人用 GPU


# ---------- 影像讀寫（支援中文路徑） ----------

def imread(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, img, quality=85):
    ok, buf = cv2.imencode(Path(path).suffix, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buf.tofile(str(path))


def jpeg(img, quality=80, max_width=None):
    if max_width and img.shape[1] > max_width:
        scale = max_width / img.shape[1]
        img = cv2.resize(img, (max_width, round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


# ---------- 串流 ----------

class Live:
    """背景持續讀取串流，只保留最新一幀；斷線自動重連。"""

    def __init__(self, url):
        self.url = url
        self.frame, self.ts, self.error = None, 0.0, ""
        self._lock, self._stop = threading.Lock(), threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000]
        is_file = os.path.isfile(self.url)  # 影片檔：照實際速度播放並循環，方便測試
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)
            if not cap.isOpened():
                self.error = "無法開啟串流（請確認網址、帳密、網路）"
            delay = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25.0) if is_file else 0
            while cap.isOpened() and not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = "" if is_file else "串流中斷，重新連線中"
                    break
                with self._lock:
                    self.frame, self.ts, self.error = frame, time.time(), ""
                if delay:
                    time.sleep(delay)
            if is_file:
                cap.release()
                continue
            cap.release()
            self._stop.wait(3)

    def latest(self):
        with self._lock:
            return self.frame, self.ts

    @property
    def connected(self):
        return self.ts > 0 and time.time() - self.ts < 5

    def stop(self):
        self._stop.set()


# ---------- 模型 ----------

class Extractor:
    """DINOv2：把畫面切成 14x14 的小格，每格輸出一個描述外觀的特徵向量。"""

    def __init__(self):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(DEVICE).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(3, 1, 1)

    @torch.no_grad()
    def __call__(self, bgr, width):
        h, w = bgr.shape[:2]
        gw = width // PATCH
        gh = max(1, round(gw * h / w))
        img = cv2.resize(bgr, (gw * PATCH, gh * PATCH), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img[:, :, ::-1].copy()).to(DEVICE).permute(2, 0, 1).float() / 255
        tokens = self.model(pixel_values=((x - self.mean) / self.std)[None]).last_hidden_state[0, 1:]
        return F.normalize(tokens, dim=-1).reshape(gh, gw, -1)


class Movers:
    """人車偵測（D-FINE，COCO 類別），用來排除正常的移動物。"""
    LABELS = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}

    def __init__(self, name="ustc-community/dfine-xlarge-obj2coco"):
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        self.proc = AutoImageProcessor.from_pretrained(name, use_fast=False, local_files_only=True)
        self.model = AutoModelForObjectDetection.from_pretrained(name, local_files_only=True).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        inputs = self.proc(images=bgr[:, :, ::-1].copy(), return_tensors="pt").to(DEVICE)
        result = self.proc.post_process_object_detection(
            self.model(**inputs), target_sizes=[(h, w)], threshold=0.3)[0]
        boxes = []
        for label, box in zip(result["labels"].tolist(), result["boxes"].tolist()):
            if self.model.config.id2label[label] in self.LABELS:
                x0, y0, x1, y1 = box
                mx, my = (x1 - x0) * 0.08, (y1 - y0) * 0.08  # 稍微放大，蓋住影子與邊緣
                boxes.append((max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)))
        return boxes


# ---------- 比對 ----------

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
    """基準畫面彼此之間的差異：正常情況下本來就會變的地方（例如時間戳、螢幕）。"""
    n = bank.shape[0]
    if n < 2:
        return torch.zeros(bank.shape[1:3], device=bank.device)
    out = []
    for i in range(n):
        out.append(distance(bank[i], torch.cat([bank[:i], bank[i + 1:]])))
    return torch.stack(out).max(0).values


def foot_in_polygon(box, polygon):
    """用框的底邊中點（接觸地面的位置）判斷是否在範圍內。"""
    if polygon is None:
        return True
    foot = ((box[0] + box[2]) / 2, box[3] - 2)
    return cv2.pointPolygonTest(polygon, foot, False) >= 0


class Detector:
    """單一攝影機的判定狀態：每格累積「連續異常秒數」。"""

    def __init__(self, bank, noise, polygon, threshold, dwell, min_patches):
        self.bank, self.noise, self.polygon = bank, noise, polygon
        self.threshold, self.dwell, self.min_patches = threshold, dwell, min_patches
        gh, gw = bank.shape[1:3]
        self.persist = np.zeros((gh, gw), np.float32)
        self.last_t = None
        self.roi_cells = None
        self.recent = []  # 最近幾秒的人車框：模型偶爾漏框一兩幀時仍然排除

    MOVER_HOLD = 3.0

    def step(self, frame, t, feats, mover_boxes):
        h, w = frame.shape[:2]
        gh, gw = self.persist.shape
        sx, sy = w / gw, h / gh
        score = (distance(feats, self.bank) - self.noise).clamp(min=0).cpu().numpy()
        anomalous = score > self.threshold

        self.recent = [(bt, b) for bt, b in self.recent if t - bt <= self.MOVER_HOLD] + [(t, b) for b in mover_boxes]
        moving = np.zeros((gh, gw), bool)
        for _, (x0, y0, x1, y1) in self.recent:
            moving[int(y0 / sy):int(np.ceil(y1 / sy)), int(x0 / sx):int(np.ceil(x1 / sx))] = True

        dt = 0.0 if self.last_t is None else min(t - self.last_t, 30.0)
        self.last_t = t
        candidate = anomalous & ~moving
        cleared = ~anomalous & ~moving
        self.persist[candidate] += dt
        self.persist[cleared] = np.maximum(self.persist[cleared] - 2 * dt, 0)
        held = candidate | (moving & (self.persist > 0))  # 被人車遮住時維持原狀態

        n, labels, stats, _ = cv2.connectedComponentsWithStats(held.astype(np.uint8), connectivity=8)
        pending, alerts = [], []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < self.min_patches:
                continue
            box = (int(x * sx), int(y * sy), int((x + bw) * sx), int((y + bh) * sy))
            if not foot_in_polygon(box, self.polygon):
                continue
            seconds = float(np.median(self.persist[labels == i]))
            (alerts if seconds >= self.dwell else pending).append((box, seconds))

        if self.polygon is not None:
            if self.roi_cells is None or self.roi_cells.shape != score.shape:
                mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(mask, [self.polygon], 1)
                self.roi_cells = cv2.resize(mask, (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
            in_roi = score[self.roi_cells]
        else:
            in_roi = score
        peak = float(in_roi.max()) if in_roi.size else 0.0
        view = self.draw(frame, score, mover_boxes, pending, alerts)
        return view, alerts, pending, peak

    def draw(self, frame, score, mover_boxes, pending, alerts):
        h, w = frame.shape[:2]
        heat = cv2.resize(score, (w, h), interpolation=cv2.INTER_CUBIC)
        level = np.clip(heat / (2 * self.threshold), 0, 1)
        color = cv2.applyColorMap((level * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = (level * 0.65)[..., None]
        view = (frame * (1 - alpha) + color * alpha).astype(np.uint8)
        thick = max(2, w // 640)
        if self.polygon is not None:
            cv2.polylines(view, [self.polygon], True, (0, 255, 255), thick)
        for x0, y0, x1, y1 in mover_boxes:
            cv2.rectangle(view, (int(x0), int(y0)), (int(x1), int(y1)), (255, 128, 0), 1)
        for (box, seconds), bgr, t in [(a, (0, 0, 255), thick + 1) for a in alerts] + \
                                      [(p, (0, 165, 255), max(1, thick - 1)) for p in pending]:
            cv2.rectangle(view, box[:2], box[2:], bgr, t)
            cv2.putText(view, f"{seconds:.0f}s", (box[0], max(20, box[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * thick, bgr, thick)
        return view
