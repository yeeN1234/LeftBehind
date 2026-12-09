# LeftBehind 場域雜物偵測

不需要雜物的圖片。只拿「正常、乾淨的畫面」當基準，偵測 RTSP 攝影機畫面中，範圍內多出來、而且停留夠久的東西。

原理：用 DINOv2 把畫面切成小格並抽出描述外觀的特徵，和基準畫面同位置比對；差異大、不是人車（D-FINE 排除）、又在同一位置持續一段時間的區塊，就視為被留下的東西。

## 安裝

需要 NVIDIA 顯示卡（CPU 也能跑，但很慢）。先依 CUDA 版本裝 PyTorch，再裝其他套件：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

```powershell
pip install -r requirements.txt
```

第一次啟動會從 Hugging Face 下載 `facebook/dinov2-small`（約 88 MB）。人車偵測的 `ustc-community/dfine-xlarge-obj2coco` 只讀本機快取，沒有的話要先下載一次：

```powershell
python -c "from transformers import AutoModelForObjectDetection as M, AutoImageProcessor as P; n='ustc-community/dfine-xlarge-obj2coco'; P.from_pretrained(n); M.from_pretrained(n)"
```

## 啟動

雙擊 `start_service.bat`，等視窗出現「共 N 支攝影機；請開 http://127.0.0.1:8090」（約 30–40 秒，載入模型），再用瀏覽器開該網址。

要讓區網其他電腦也能看：

```powershell
python clutter_service.py --host 0.0.0.0
```

這個網頁沒有登入機制，開放區網前請確認可以接受同網段的人都能操作。

## 加一支攝影機

1. 左上「＋ 新增」，填名稱與 RTSP 網址。
   - 海康：`rtsp://帳號:密碼@IP:554/Streaming/Channels/101`
   - 大華：`rtsp://帳號:密碼@IP:554/cam/realmonitor?channel=1&subtype=0`
   - 也可以填本機影片檔路徑，會以實際速度循環播放，用來測試。
2. 「編輯範圍」：在畫面上點出地面上不該放東西的區域（左鍵加點、右鍵刪最後一點），按「儲存範圍」。不圈就是整個畫面。
3. 確認範圍內現在是乾淨的，按「重建基準」（約 20 秒）。範圍內有人車的畫面會自動略過。

完成後就開始偵測：熱圖越紅表示和平常越不一樣；橘框是「觀察中」（還沒滿停留時間），紅框是告警。右側是告警紀錄，點縮圖可看大圖。

## 日常操作

| 情況 | 做法 |
|---|---|
| 現場擺設改了（新增機台、貨架移位），一直誤報 | 確認現場是新的正常狀態後按「目前畫面設為正常」 |
| 晚上切成紅外線、關燈後一直誤報 | 在那個時段按一次「目前畫面設為正常」；基準會同時保留白天和晚上 |
| 小東西抓不到 | 設定裡把「運算寬度」調大（例如 1288），然後重建基準 |
| 誤報太多 | 調高「異常門檻」（例如 0.4），或拉長「停留秒數」 |

## 設定說明

| 項目 | 預設 | 說明 |
|---|---|---|
| 異常門檻 | 0.3 | 和基準的差異超過多少算異常。越低越敏感 |
| 停留秒數 | 60 | 同位置持續異常多久才告警 |
| 運算間隔 | 1 秒 | 每幾秒算一次；雜物是靜止的，1–5 秒都可以 |
| 最小區塊 | 2 格 | 一格約為運算寬度的 1/68；小於此格數視為雜訊 |
| 運算寬度 | 952 | 越大越能抓小東西，也越慢；改了要重建基準 |
| 基準上限 | 60 張 | 「設為正常」累加時最多保留幾張，超過丟最舊的 |
| 排除人車 | 開 | 用人車偵測把人、車、機車等排除 |

## 檔案

- `clutter_service.py`：服務本體（網頁、API、背景偵測）
- `clutter_core.py`：偵測核心（DINOv2 特徵比對、人車排除、停留判定）
- `static/index.html`：網頁介面
- `data/cameras.json`：攝影機設定，**含 RTSP 帳密明文**，不要外流
- `data/<攝影機 id>/`：該攝影機的基準 `bank.npz`、範圍 `roi.json`、建基準時的畫面 `baseline.jpg`
- `data/events.jsonl`、`data/events/`：告警紀錄與當下截圖
- `clutter_proto.py`：早期的命令列原型，服務不需要它
- `VERSION`、`CHANGELOG.md`：版本號與版本紀錄

整個 `data/` 都在 `.gitignore` 裡，不會進版控。

## 已知限制

- 和地面顏色材質幾乎一樣的東西（灰地上的灰板子）抓不到。
- 人站著不動、又沒被人車模型認出來（太遠、被遮一半），超過停留時間會誤報。
- 攝影機被移動或變焦後，整個畫面都會變異常，要重建基準。
- 人車偵測（D-FINE）的權重是讀本機快取；換電腦時要先下載 `ustc-community/dfine-xlarge-obj2coco`，否則會自動改成不排除人車。
