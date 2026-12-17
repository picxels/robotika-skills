---
name: wilor-hamer-3d-hands-amd-halo
description: Sub-centimeter 3D hand & finger tracking (HaMeR ViT-H MIT + WiLoR CVPR 2025) on AMD Strix Halo ROCm 10.0 & NVIDIA GPUs with Python 3.14 zero-chumpy MANO loading, FP16 2.5x acceleration, PPE glove Oracle-BBox workflow, and commercial Blender Rigify retargeting.
version: 1.0.0
tested_on: AMD Ryzen AI MAX+ 395 Strix Halo (128 GB unified, Radeon 8060S gfx1151, ROCm 10.0, PyTorch 2.13.0)
issue: "#034"
slug: 2026-12-16-lab-wilor-hamer-hands
---

# Sub-cm 3D Hand & Finger Tracking Skill (HaMeR ViT-H & WiLoR — Issue #034)

Use this skill whenever an agent or production pipeline needs **millimeter-accurate 3D articulated hand & finger tracking** for macro industrial procedures (Lockout/Tagout padlocks, electrical wiring, PCB soldering), fine crafts (needle threading, assembly), or tight close-ups where full-body mocap (`FlowHMR #027` SMPL-H) softens fingertips.

---

## 1. Decision Matrix (Pick the Right Engine Immediately)

| Need | Pick This | Measured Halo ROCm 10.0 Performance | Legal Gate |
| :--- | :--- | :--- | :--- |
| **Commercial 3D hand tracking / video control** *(DEFAULT WINNER)* | **`HaMeR ViT-H` (FP16)** + clean BBoxes (SAM 2 / GroundingDINO) + **Blender Rigify retarget** | **`30.17 ms/hand` (`8.53 fps`, `7.03 s` / 60f)** · `26.67 mm` jitter (`-5.5%` smoother) · `+5.71 GB` ΔGTT | **MIT weights** + **Apache-2.0 boxes** + commercial rig (NEVER ship raw MANO mesh!) |
| **Internal R&D ultra-tight wire/needle pinch** *(sub-8 mm)* | **`WiLoR` (FP16)** (`detector.pt` bare skin / SAM 2 gloved) | **`28.28 ms/hand` (`9.11 fps`, `6.59 s` / 60f)** · `7.54 mm` solder pinch · `+4.47 GB` ΔGTT | **RED (`CC-BY-NC-ND` + `AGPL-3.0` YOLO + `MANO` NC)** — R&D only! |
| **Ultra-fast 2D hand landmarks (bare/gloved skin)** | **`RTMPose-M-Hand5`** (`fastforks-core 0.4.1`) | `6.1 ms/img` · `+0.96 GB` · `14.4–28.6 px` vs 3D (breaks on metallic bionic: `149.8 px`) | **Apache-2.0** (2D-only, needs upstream BBox) |
| **Macro craft / industrial / moving video** | **DO NOT USE `MediaPipe Hand Landmarker`** | `0/6` full-frame, **`0/11` cropped macro**, **`11/233` (`4.7%`) video recall** | **DISQUALIFIED** for macro & side-profile grips! |

---

## 2. Five Mandatory Bench Guardrails (Violating Any Causes Failure)

1. **ALWAYS Enable FP16 Autocast on ROCm 10.0 & CUDA:**
   - Wrap inference in `torch.autocast(device_type="cuda", dtype=torch.float16)`.
   - Measured speedup on Halo: **`2.49×` on WiLoR** (`70.58 → 28.28 ms/hand`) and **`2.05×` on HaMeR** (`61.96 → 30.17 ms/hand`).
   - Measured 3D accuracy delta across all 778 MANO vertices: **`0.04–0.08 mm`** (zero visible loss, identical temporal jitter).
2. **NEVER Trust Skin-Biased Hand Detectors on PPE Gloves, Prosthetics, or Bionic Hands:**
   - WiLoR YOLO (`detector.pt`) returned **`0/2` (`max conf = 0.000` even at `conf=0.05`)** on yellow/black Kevlar safety gloves and titanium watchmaker hands, and `0/48` frames on mirror-chrome video.
   - **HOWEVER**, our Oracle-BBox Rescue proved BOTH `HaMeR` and `WiLoR` reconstruct all 10 gloved fingers (`5.68 mm` delta, `14.4 px` fingertip lock) and bionic fingers (`5.06 mm` delta) cleanly once given bounding boxes!
   - **Fix:** Replace YOLO with **SAM 2** mask tracking, **GroundingDINO** (`"gloved hand"`), or **FlowHMR / RTMPose wrist-projected bounding boxes** whenever hands wear PPE gloves or metallic finishes.
3. **NEVER Install `Detectron2`, `chumpy`, or `pyrender` on Python 3.14 / ROCm 10.0:**
   - Stock `hamer/demo.py` requires full-body `Detectron2` (fails compilation on Python 3.14 and fails on disembodied macro close-ups). Feed `[x1, y1, x2, y2]` + `is_right` directly to `ViTDetDataset`.
   - Use the **15-line pure-NumPy `_ChObj` unpickler** + headless `pyrender` stub below, **strictly registered AFTER `import torch`** (registering before `import torch` crashes `torch._library` with `TypeError: <module 'pyrender'> is a built-in module`).
4. **Watch Specular Mirror-Chrome & Default YOLO Thresholds:**
   - On bare skin with WiLoR YOLO, keep `conf >= 0.30` (`conf=0.20` spawns ghost duplicate boxes).
   - Mirror-chrome surfaces double cross-model disagreement to `16.06 mm`; prefer **HaMeR ViT-H** (tighter cylindrical grip `71.52 mm` vs WiLoR `84.46 mm` index splay) or matte/diffuse proxy props.
5. **Commercial Legal Firewall (MPI MANO & WiLoR):**
   - Never deliver raw MPI `MANO` mesh renders or `.obj`/`.glb` files in commercial client projects without an MPI commercial MANO license.
   - Instead, run **HaMeR ViT-H (`MIT`)**, export only the **16 bone rotations** (`global_orient [1,3,3]` + `hand_pose [15,3,3]`), and retarget them onto a commercial **Blender Rigify / MetaHuman** hand rig. Never use WiLoR (`CC-BY-NC-ND` + `AGPL-3.0`) in commercial delivery pipelines.

---

## 3. Isolated ROCm 10.0 Installation & Verification

```bash
mkdir -p ~/robotika-lab/hands-showdown && cd ~/robotika-lab/hands-showdown
python3 -m venv .venv
# Inherit host ROCm PyTorch via .pth (NEVER let pip overwrite ROCm torch!):
# cp /path/to/rocm_shared.pth .venv/lib/python3.14/site-packages/
source .venv/bin/activate

git clone --depth 1 https://github.com/geopavlakos/hamer.git
pip install --no-deps \
  yacs smplx timm einops scipy opencv-python-headless trimesh \
  pytorch-lightning lightning-utilities torchmetrics \
  omegaconf hydra-core webdataset braceexpand pyyaml tqdm
```

Place downloaded weights:
- `hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt` (`2.6 GB`, MIT) + `hamer/_DATA/hamer_ckpts/model_config.yaml`
- `hamer/_DATA/data/mano/MANO_RIGHT.pkl` + `MANO_LEFT.pkl` (`7.4 MB`, from `https://mano.is.tue.mpg.de/`)

---

## 4. Production Detectron2-Free HaMeR FP16 Inference Script (Python 3.14 + NumPy 2.x Safe)

```python
import inspect, os, sys, types
import cv2
import numpy as np
import torch  # MUST import BEFORE shims!

# --- Python 3.14 + NumPy 2.x + Zero-Chumpy + Headless PyRender Shims ---
for _a, _t in [("bool", bool), ("int", int), ("float", float),
               ("complex", complex), ("object", object), ("str", str), ("unicode", str)]:
    if not hasattr(np, _a):
        setattr(np, _a, _t)
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = lambda fn: inspect.ArgSpec(*inspect.getfullargspec(fn)[:4])

class _ChObj:
    def __setstate__(self, state):
        if isinstance(state, dict) and "x" in state:
            self.r = np.asarray(state["x"])
        elif isinstance(state, dict):
            self.__dict__.update(state)
            if "r" not in self.__dict__:
                for k in ("x", "a", "arr"):
                    if k in state:
                        self.r = np.asarray(state[k]); break
        else:
            self.r = np.asarray(state)
    def _arr(self): return np.asarray(getattr(self, "r", getattr(self, "x", None)))
    def __array__(self, dtype=None, copy=None): return np.asarray(self._arr(), dtype=dtype)
    def __getitem__(self, idx): return self._arr()[idx]
    def __len__(self): return len(self._arr())
    def __getattr__(self, name):
        if name in ("r", "x", "__setstate__", "__getstate__"):
            raise AttributeError(name)
        return getattr(self._arr(), name)

for _mn in ("chumpy", "chumpy.ch", "chumpy.reordering", "chumpy.ch_ops"):
    _m = types.ModuleType(_mn); _m.__file__ = __file__
    _m.Ch = _ChObj; _m.Select = _ChObj; _m.array = np.asarray
    sys.modules[_mn] = _m
sys.modules["chumpy"].ch = sys.modules["chumpy.ch"]
sys.modules["chumpy"].reordering = sys.modules["chumpy.reordering"]

class _DummyPR:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return self
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return _DummyPR()
_pr = types.ModuleType("pyrender"); _pr.__file__ = __file__
_pr.__getattr__ = lambda n: (_ for _ in ()).throw(AttributeError(n)) if n.startswith("__") else _DummyPR()
_pr.OffscreenRenderer = _DummyPR
_pr.constants = types.SimpleNamespace(RenderFlags=types.SimpleNamespace(RGBA=0, FLAT=0))
sys.modules["pyrender"] = _pr
sys.modules["pyrender.constants"] = _pr.constants

# --- Load HaMeR ViT-H (MIT) ---
HAMER_DIR = os.path.expanduser("~/robotika-lab/hands-showdown/hamer")
os.chdir(HAMER_DIR)
sys.path.insert(0, HAMER_DIR)
from hamer.models import load_hamer
from hamer.utils import recursive_to
from hamer.datasets.vitdet_dataset import ViTDetDataset
from hamer.utils.renderer import cam_crop_to_full

def infer_hands_hamer_fp16(model, cfg, img_bgr, boxes_xyxy, is_right_flags, device):
    """Run HaMeR ViT-H FP16 directly on hand boxes (bare skin, PPE gloves, or bionic hands)."""
    ds = ViTDetDataset(cfg, img_bgr, np.asarray(boxes_xyxy, np.float32),
                       np.asarray(is_right_flags, np.float32), rescale_factor=2.0)
    batch = recursive_to(next(iter(torch.utils.data.DataLoader(ds, batch_size=len(boxes_xyxy)))), device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        out = model(batch)
    pred_cam = out["pred_cam"].float()
    pred_cam[:, 1] = (2 * batch["right"] - 1) * pred_cam[:, 1]
    focal = float(cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * batch["img_size"].float().max().item())
    cam_t = cam_crop_to_full(pred_cam, batch["box_center"].float(),
                             batch["box_size"].float(), batch["img_size"].float(), focal).detach().cpu().numpy()
    results = []
    for i in range(len(boxes_xyxy)):
        is_r = int(round(float(batch["right"][i].item())))
        joints_3d = out["pred_keypoints_3d"][i].detach().float().cpu().numpy()
        joints_3d[:, 0] = (2 * is_r - 1) * joints_3d[:, 0]
        results.append({
            "is_right": is_r,
            "focal": focal,
            "cam_t": cam_t[i].tolist(),
            "pinch_mm": float(np.linalg.norm(joints_3d[4] - joints_3d[8]) * 1000.0),
            "global_orient_3x3": out["pred_mano_params"]["global_orient"][i].detach().float().cpu().numpy().tolist(),
            "hand_pose_15x3x3": out["pred_mano_params"]["hand_pose"][i].detach().float().cpu().numpy().tolist(),
            "joints_3d": joints_3d.tolist(),
        })
    return results
```

---

## 5. Multi-Angle Blender & Video Control Mixing Chain

1. **Detect Boxes:** Bare skin → fast hand detector (`conf >= 0.30`); **PPE Gloves / Industrial / Bionic** → **SAM 2** or **GroundingDINO** (`"gloved hand"`).
2. **Track 3D Pose:** Run `infer_hands_hamer_fp16()` (`30.2 ms/hand`, `8.53 fps` on Halo, `0 kB` swap, `0.000 GB` leak).
3. **Commercial Retarget:** Map `global_orient_3x3` + `hand_pose_15x3x3` onto a commercial **Blender Rigify / MetaHuman** hand rig (and import tool CAD props like padlocks/valves from Issue `#029` / `#021`).
4. **Render Control Passes:** Lock Blender camera focal length `lens = focal * 36.0 / img_w` and export Depth + Camera-Space Normals to drive `LTX-2.5` or `Paint a Plate #022` cleanly from any camera angle.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-16-lab-wilor-hamer-hands · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-16-lab-wilor-hamer-hands/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
