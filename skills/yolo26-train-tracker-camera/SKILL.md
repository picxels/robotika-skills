---
name: yolo26-traintracker-jetson
description: Deploy, benchmark, and troubleshoot Ultralytics YOLO26n/s/m and EdjeElectronics/Train-and-Deploy-YOLO-Models on NVIDIA Jetson Orin Nano Super (JetPack 6.2.3 / L4T R36.5.2 / TensorRT 10.3 FP16), bypassing the JetPack 6.1 installer block, CUDA 13 PyPI wheel mismatch, headless Qt xcb crash, per-frame double-counting, and stock COCO rail-car blind spots.
---

# YOLO26 + TrainTracker on Jetson Orin Nano Super (JetPack 6.2.3 · TensorRT 10.3)

Use this skill whenever an agent or builder needs to deploy **Ultralytics YOLO26 (`yolo26n`, `yolo26s`, `yolo26m`)** or **EdjeElectronics/Train-and-Deploy-YOLO-Models** on an **NVIDIA Jetson Orin Nano Super (8 GB, JetPack 6.2.3, L4T R36.5.2, CUDA 12.6.68 `sm_87`, TensorRT 10.3.0.30)**.

## 1. Decision Gate & License Wall (READ FIRST)

- **License (`AGPL-3.0`):** `Ultralytics 8.4.247`, `YOLO26`/`YOLO11`/`YOLOv8` weights, and `EdjeElectronics/Train-and-Deploy-YOLO-Models` are licensed under **`AGPL-3.0`**. Commercial closed-source or network-service deployment requires open-sourcing derivatives/services or purchasing an Ultralytics Enterprise license.
- **Measured Bench Scorecard (`6.2 / 10`):**
  - **Upstream out-of-the-box breaks on JetPack 6.2.3:** `utils/jetson_install_yolo.sh` hard-exits on `L4T R36.5.2`; plain `pip install ultralytics` pulls `torch 2.14.1+cu130` (fails CUDA init); `yolo_detect.py` core-dumps headless (`qt.qpa.xcb`); and naive per-frame `object_count` inflates a single train into `271–442` detections.
  - **Patched TensorRT 10.3 + ByteTrack works fast:** `736×1280` `YOLO26s` FP16 catches approaching trains ~3 seconds earlier than `640×640` and tracks `80` dense night street pedestrians (`+57%` vs `640`'s `51`), running **`42.3–42.5 FPS`** headless on `720p` input (`MAXN_SUPER`), **`31.3–40.8 FPS`** at `15W` (`8.7–11.4 W`), and **`15.3–19.9 FPS`** on `1080p` feeds.
  - **Stock COCO cannot count individual rail cars:** Stock `YOLO26s` puts one giant `train` box over the entire locomotive + freight consist, drops boxes during close-up pass-by, splits `1` train into `2–6` IDs, and mislabels railway semaphores & catenary poles as `traffic light` (`9–21` IDs). Custom dataset fine-tuning is mandatory for rail-car classification.

## 2. Six Mandatory Bench-Verified Guardrails

1. **Do NOT Run `utils/jetson_install_yolo.sh` on JetPack 6.2.x:** It checks `L4T_REVISION == 4*` and immediately exits on `R36.5.2` (`Please install JetPack 6.1`). It also runs global `pip install` and `sudo apt-get`.
2. **Never Use Default PyPI `torch` on JetPack 6.2.3 (`cu130` vs `CUDA 12.6`):** Default `pip install ultralytics` installs `torch==2.14.1+cu130`, causing `UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12060)` (`torch.cuda.is_available() == False`). Use an isolated `--without-pip --system-site-packages` venv (so system `tensorrt==10.3.0` is visible) with `torch-2.5.0a0+872d972e41.nv24.08`, `torchvision-0.20.0a0+afc54f7`, and `nvidia-cusparselt-cu12==0.8.1` prepended to `LD_LIBRARY_PATH` (zero `apt` mutation).
3. **Never Run Unmodified `yolo_detect.py` Headlessly or With `waitKey(5)`:** Without `$DISPLAY`, `cv2.imshow` aborts (`qt.qpa.xcb: could not connect to display ... core dumped`). Even with a display, `cv2.waitKey(5)` caps throughput `-31%` to `-39%` (`40.6 → 29.3 FPS` at `640`, `40.7 → 25.9 FPS` at `736×1280`). Use `model.track(..., persist=True, tracker="bytetrack.yaml")` headlessly and stream/log to disk without `imshow`.
4. **Budget `9 Minutes` for Uncached `yolo export` — Or Set `end2end: False` When Wrapping `trtexec`:** `yolo export format=engine half=True` (note: Ultralytics `8.4.247` warns `half` is deprecated in favor of `quantize=16`) takes **`477.6 s`** (`yolo26n`, `8.0 MB`, `2.86 GB` CPU) and **`545.1 s`** (`yolo26s`, `21.6 MB`, `3.01 GB` CPU). If you compile faster via `yolo export format=onnx` + `/usr/src/tensorrt/bin/trtexec --fp16 --timingCacheFile` and prepend the 4-byte Ultralytics JSON metadata header, **MUST set `"end2end": False, "head": "Detect"`** (`YOLO26` in `8.4.247` outputs `[1, 84, 8400]` / `[1, 84, 19320]`; setting `end2end: True` crashes with `KeyError: 80`).
5. **Know `YOLO26s` vs `YOLOv8s` / `YOLO11s` Speed Reality:** In pure `trtexec` FP16 (`MAXN_SUPER` `640×640`), `YOLO26n` hits `246.1 qps` (`4.03 ms`, `15.1 W`), `YOLOv8s` `159.5 qps` (`6.26 ms`, `19.5 W`), `YOLO11s` `152.8 qps` (`6.53 ms`, `18.7 W`), **`YOLO26s` `151.7 qps` (`6.58 ms`, `18.5 W`)**, and `YOLO26m` `76.5 qps` (`13.01 ms`, `20.2 W`). `YOLO26s` does **not** run faster than `YOLOv8s` or `YOLO11s` on TensorRT 10.3; CPU resize + `.cpu()` sync caps Python E2E around `42–51 FPS` (`720p`) and `15–31 FPS` (`1080p`).
6. **Use `736×1280` for Distant Targets + Fine-Tune Custom Classes:** `736×1280` (`13.77 ms` `trtexec`, `71.8 qps`) spots approaching locomotives ~3 s earlier than `640×640`, but still needs custom training (`locomotive`, `boxcar`, `tanker`) to avoid false `traffic light` catenary/signal detections (`9–21` IDs) and close-up `train` ID fragmentation (`2–6` IDs for `1` train).

## 3. Verified JetPack 6.2.3 Isolated Install & Export Commands

```bash
# Step 1 — Create isolated venv inheriting system TensorRT 10.3 (zero apt mutation)
python3 -m venv --without-pip --system-site-packages ~/yolo26-venv
curl -sSf https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
~/yolo26-venv/bin/python3 /tmp/get-pip.py && rm -f /tmp/get-pip.py

~/yolo26-venv/bin/pip install ultralytics==8.4.247 onnx onnxslim numpy==1.26.4 opencv-python==4.10.0.82 nvidia-cusparselt-cu12==0.8.1
~/yolo26-venv/bin/pip install --force-reinstall --no-deps \
  https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.5.0a0+872d972e41.nv24.08-cp310-cp310-linux_aarch64.whl \
  https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.20.0a0+afc54f7-cp310-cp310-linux_aarch64.whl

export LD_LIBRARY_PATH=~/yolo26-venv/lib/python3.10/site-packages/nvidia/cusparselt/lib:${LD_LIBRARY_PATH:-}
export PATH=~/yolo26-venv/bin:$PATH

# Step 2 — Verify CUDA + TensorRT 10.3
python3 -c "import torch, ultralytics, tensorrt; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__, tensorrt.__version__)"

# Step 3 — Export widescreen 736x1280 FP16 TensorRT engine (~9-11 min uncached; run once on target Jetson)
sudo nvpmodel -m 2   # MAXN_SUPER
yolo export model=yolo26s.pt format=engine quantize=16 imgsz=736,1280 device=0

# Step 4 — Headless ByteTrack object counter (no cv2.imshow crash, unique ID counting)
python3 -c '
import cv2
from ultralytics import YOLO
m = YOLO("yolo26s.engine", task="detect")
cap = cv2.VideoCapture("input.mp4")
seen = {}
while True:
    ok, frame = cap.read()
    if not ok: break
    res = m.track(frame, imgsz=[736, 1280], persist=True, tracker="bytetrack.yaml", verbose=False, conf=0.35)[0]
    if res.boxes is not None and res.boxes.id is not None:
        for cid, tid in zip(res.boxes.cls.cpu().numpy().astype(int), res.boxes.id.cpu().numpy().astype(int)):
            seen.setdefault(m.names[cid], set()).add(int(tid))
cap.release()
print({k: len(v) for k, v in seen.items()})
'
```

## 4. Reference Sources

- Upstream tutorial repo: `https://github.com/EdjeElectronics/Train-and-Deploy-YOLO-Models`
- Tutorial walkthrough: `https://www.youtube.com/watch?v=lWEdgNX2uWk`
- Ultralytics YOLO26 docs: `https://docs.ultralytics.com/models/yolo26/`
- Ultralytics Jetson guide: `https://docs.ultralytics.com/guides/nvidia-jetson/`
- Robotika Magazine Issue #010 / #043 dossier: `https://robotikamagazine.com/issues/2026-12-11-yolo26-train-tracker-camera`
