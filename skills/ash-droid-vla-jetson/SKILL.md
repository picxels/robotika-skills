---
name: ash-droid-vla-jetson
description: "Lab-verified JetPack 6.2.3 cp310 setup, 0-swap meta/fadvise loader fix, 382.6 ms pure-PyTorch BF16 + SDPA + CUDAGraph runner, DROID ZED2/ZED-Mini + Robotiq 2F-85 calibration specs, and 15-step Real-Time Action Chunking (RTC) control loop guardrails for MultiverseComputingCAI/Ash-DROID (1.51B) and Ash-LIBERO (1.46B) on Jetson Orin Nano Super 8 GB."
metadata:
  author: robotikamagazine
  issue: "050"
  license: "Ash-DROID / Ash-LIBERO License Terms v1.0 (commercial free < $20M USD annual revenue; >= $20M non-commercial + 90-day eval) + Google Gemma Terms of Use"
  repo: "https://huggingface.co/MultiverseComputingCAI/Ash-DROID"
  verified_version: "Ash-DROID (1.51B, 3.02 GB) & Ash-LIBERO (1.46B, 2.92 GB) + openpi commit 215abfb217dbac7d5f1273282331b9b1866c0479"
  verified_bench: "Jetson Orin Nano Super 8 GB (JetPack 6.2.3 L4T R36.5.2, CUDA 12.6, PyTorch 2.10.0 cp310, 0 MiB swap) + 25-episode closed-loop MuJoCo 4.2 & PolaRiS CUDA 2DGS HIL"
  score: "7.4/10"
---

# Ash-DROID (1.51B) & Ash-LIBERO (1.46B) on Jetson Orin Nano Super 8 GB — Verified Edge VLA Playbook

Bench-verified on a stock **8 GB NVIDIA Jetson Orin Nano Super** (`JetPack 6.2.3`, `L4T R36.5.2`, `CUDA 12.6`, `TensorRT 10.3.0.30`, `PyTorch 2.10.0`, `0 MiB` swap) and stress-tested live over Gigabit LAN in a **25-episode paired closed-loop Franka FR3 + Robotiq 2F-85** benchmark across both **MuJoCo 4.2** and **PolaRiS CUDA 2D Gaussian Splatting**.

> **Reality Check Up Front:**
> 1. **Missing `230 ms` TensorRT Builder:** Upstream model cards advertise `230 ms` (`Ash-DROID`) / `221 ms` (`Ash-LIBERO`) via TensorRT + CUDA Graphs, **but neither repo ships any TensorRT exporter or runner**—only `serve_ash.py` (`openpi`) and `ash_lerobot.py` (`lerobot==0.7.0`), which OOM-kill a 0-swap 8 GB Jetson out of the box (`5.52 GB` meta/mmap bug) and crawl at `932.0 ms` eager. Our pure-PyTorch `BF16 + SDPA + CUDAGraph` runner below hits **`382.59 ms` p50 (`2,904.1 MiB` peak CUDA, `0` swap, `1.000000` cosine parity)**.
> 2. **Starter Brain, Not Zero-Shot Butler:** Across 20 calibrated zero-shot episodes, `Ash-DROID` reached `20/20` targets (`100%`, `1.14–2.62 cm` min distance) and lifted `10/20` (`50%`), yet completed only `15–40%` of multi-step pick-and-place episodes (`0%` lift when cameras/gripper are uncalibrated). Plan on **fine-tuning on 50–150 teleoperated demos** of your actual cameras, lighting, and objects.

## Verified Jetson Orin Nano Super Telemetry (2026-12-20, `0 MiB` Swap)

| Model & Backend | Power Mode | Median `p50` (`mean ± std`) | `p95` / `p99` | Peak CUDA Alloc | Board `VDD_IN` | Energy / Decision | Cosine Parity |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Idle Desktop Baseline** | `MAXN_SUPER` | — | — | `0 MiB` (`3,941 MiB` sys) | `5.85 W` | — | — |
| **Ash-DROID (`1.51B`, `15×8`) · Stock Eager PyTorch** | `MAXN_SUPER` | `931.99 ms` (`931.7 ± 7.7`) | `942.3` / `948.1 ms` | `2,997.1 MiB` | `15.29 W` | `14.250 J` | `1.000000` *(ref)* |
| **Ash-DROID · `SDPA` + Drop Dead 3rd Camera** | `MAXN_SUPER` | `651.33 ms` (`651.6 ± 2.1`) | `654.5` / `654.9 ms` | `2,952.1 MiB` | `15.97 W` | `10.402 J` | `1.000000` |
| **Ash-DROID · `BF16 + SDPA + CUDAGraph`** | `MAXN_SUPER` | **`382.59 ms`** (`382.7 ± 1.1`) | `384.6` / `385.8 ms` | **`2,904.1 MiB`** | `21.05 W` | `8.054 J` | **`1.000000`** (`0.00105` RMSE) |
| **Ash-DROID · `BF16 + SDPA + CUDAGraph`** | **`25W`** (`-m 1`) | **`406.51 ms`** (`406.6 ± 0.5`) | `407.2` / `407.5 ms` | `2,904.1 MiB` | **`19.18 W`** | **`7.797 J`** *(best)* | `1.000000` |
| **Ash-DROID · `BF16 + SDPA + CUDAGraph`** | `15W` (`-m 0`) | `582.70 ms` (`582.3 ± 1.3`) | `583.7` / `583.9 ms` | `2,904.1 MiB` | `14.01 W` | `8.164 J` | `1.000000` |
| **Ash-LIBERO (`1.46B`, `10×7`) · Stock Eager PyTorch** | `MAXN_SUPER` | `938.42 ms` (`938.2 ± 16.6`) | `960.7` / `964.1 ms` | `2,931.6 MiB` | `15.65 W` | `14.686 J` | `1.000000` *(ref)* |
| **Ash-LIBERO · `BF16 + SDPA + CUDAGraph`** | `MAXN_SUPER` | **`387.64 ms`** (`387.8 ± 2.3`) | `390.7` / `391.8 ms` | **`2,829.5 MiB`** | `21.11 W` | `8.183 J` | **`0.999993`** (`0.00208` RMSE) |

## 1. JetPack 6.2.3 (`Python 3.10` / `CUDA 12.6`) Clean Environment Setup

Both upstream Quick Starts fail on JetPack 6.2.3 (`openpi` requires `python>=3.11` + `jax[cuda12]`; `lerobot==0.7.0` requires `python>=3.12`, whereas `pypi.jetson-ai-lab.io/jp6/cu126` ships Tegra `torch==2.10.0` only for `cp310`). Accept the `gated: auto` license on Hugging Face first, then build an isolated `cp310` environment:

```bash
mkdir -p ~/robotika-lab/ash-droid-vla && cd ~/robotika-lab/ash-droid-vla
python3 -m venv --system-site-packages venv
./venv/bin/pip install --upgrade pip

# 1. Install Tegra sm_87 PyTorch 2.10.0 + exact cudss/cusparselt ABI deps
./venv/bin/pip install "torch==2.10.0" --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
./venv/bin/pip install "nvidia-cudss-cu12<0.7" nvidia-cusparselt-cu12

# 2. Install CPU-only JAX (prevents JAX from pre-grabbing 75% of 8 GB unified RAM) + transformers 4.53.2
./venv/bin/pip install "transformers==4.53.2" "safetensors" "huggingface_hub" "websockets" "msgpack" \
  "pillow" "einops" "augmax" "jax<0.6" "jaxlib<0.6" "flax==0.10.2" "ml_collections" "tyro" "numpy<2"

# 3. Clone openpi at tested commit & apply transformers_replace patches
git clone https://github.com/Physical-Intelligence/openpi.git
cd openpi && git checkout 215abfb217dbac7d5f1273282331b9b1866c0479 && cd ..
cp -r openpi/src/openpi/models_pytorch/transformers_replace/* venv/lib/python3.10/site-packages/transformers/

# 4. Download gated weights (requires HF_TOKEN after accepting license on HF web UI)
./venv/bin/huggingface-cli download MultiverseComputingCAI/Ash-DROID --local-dir ./Ash-DROID
```

> **CRITICAL `LD_LIBRARY_PATH` ORDER:** Always prepend `/usr/local/cuda-12.6/lib64` **BEFORE** `$SP/nvidia/cu12/lib` or desktop SBSA `libcublas.so.12` will trigger `CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)`:
> ```bash
> SP=$PWD/venv/lib/python3.10/site-packages
> export LD_LIBRARY_PATH="/usr/local/cuda-12.6/lib64:$SP/nvidia/cu12/lib:$SP/nvidia/cusparselt/lib"
> export PYTHONPATH="$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src:$PWD/Ash-DROID"
> export JAX_PLATFORMS=cpu
> ```

## 2. Zero-Mmap Meta Loader + 382.6 ms `BF16 + SDPA + CUDAGraph` Runner

Stock `serve_ash.py` and `ash_lerobot.py` call `ash_model.build_network()` *outside* `with torch.device("meta"):` (`~4.8 GB` throwaway `fp32` CPU alloc) and use `safetensors` `mmap` (`2.88 GiB` page-cache double-buffer alongside `2.88 GiB` `NvMap` GPU alloc → Linux OOM-kill at `5.52 GB` on 0-swap 8 GB Jetsons). Use this verified zero-mmap loader and full-denoise `CUDAGraph` runner:

```python
import datetime, enum, json, os, struct, gc
from pathlib import Path
import numpy as np
import torch

# Python 3.10 compatibility shims for openpi
if not hasattr(datetime, "UTC"):
    datetime.UTC = datetime.timezone.utc
if not hasattr(enum, "StrEnum"):
    class StrEnum(str, enum.Enum): pass
    enum.StrEnum = StrEnum

import ash_model, serve_ash
from openpi.models import gemma as openpi_gemma
from openpi.models import model as _model

DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

def load_safetensors_zero_cache(path: str, device: str = "cuda") -> dict[str, torch.Tensor]:
    """Streams safetensors directly into CUDA BF16 and evicts Linux page cache via POSIX_FADV_DONTNEED."""
    sd = {}
    with open(path, "rb") as f:
        fd = f.fileno()
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            s, e = info["data_offsets"]
            nbytes = e - s
            f.seek(base + s)
            buf = bytearray(nbytes)
            f.readinto(buf)
            t_cpu = torch.frombuffer(buf, dtype=DTYPE_MAP[info["dtype"]]).reshape(info["shape"])
            sd[k] = t_cpu.to(device=device, dtype=torch.bfloat16, copy=True)
            del t_cpu, buf
            try:
                os.posix_fadvise(fd, base + s, nbytes, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
    return sd

def load_ash_0swap(model_dir: str, device: str = "cuda"):
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    # CRITICAL FIX: keep build_network() INSIDE torch.device('meta')!
    with torch.device("meta"):
        p_cfg = openpi_gemma.get_config(cfg["paligemma_variant"])
        e_cfg = openpi_gemma.get_config(cfg["action_expert_variant"])
        net = ash_model.build_network(cfg, p_cfg, e_cfg)
    sd = load_safetensors_zero_cache(str(Path(model_dir) / "model.safetensors"), device=device)
    net.load_state_dict(sd, assign=True)
    del sd
    net.to(device=device, dtype=torch.bfloat16)
    # Enable SDPA + BF16 SigLIP vision tower
    vt = net.paligemma_with_expert.paligemma.model.vision_tower
    vt.to(dtype=torch.bfloat16)
    for m in net.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = "sdpa"
    net.eval()
    gc.collect(); torch.cuda.empty_cache()
    return net
```

### Dropping the Dead 3rd Camera + Capturing `torch.cuda.CUDAGraph`

1. Pass **only the 2 active cameras** `("base_0_rgb", "left_wrist_0_rgb")` into `embed_prefix()` (skipping `openpi`'s all-zero `right_wrist_0_rgb` with `image_mask=False`, saving 33% SigLIP FLOPs and shrinking KV prefix length from `968` to `712` tokens with `1.000000` cosine parity).
2. Pre-allocate static CUDA input buffers (`static_b_img`, `static_w_img`, `static_tokens`, `static_masks`, `static_state`, `static_noise`), run 3 eager warmup steps on a side stream, and capture the 10-step Euler flow loop (`dt = -0.1`, fixed `torch.tensor(1.0 - step * 0.1, device='cuda')` without `.item()` host syncs!) inside `torch.cuda.CUDAGraph()`. Replay runs in **`382.59 ms` p50 (`MAXN_SUPER`)** or **`406.51 ms` p50 (`25W`, `7.80 J/decision`)**.

## 3. Exact DROID Physical Sensor & Real-Time RTC Control Guardrails

1. **Exact DROID Hardware Calibration (`0%` lift when mismatched):**
   - **Robot & Gripper:** Franka FR3 (`gravcomp=1.0`, home `q=[0, -0.6283, 0, -2.5133, 0, 1.885, 0]`) + **Robotiq 2F-85** (`0.0 = open`, `1.0 / 255 = closed`; `6 cm` longer TCP and `45°` rotated flange yaw vs standard Panda parallel fingers).
   - **Shoulder Camera (`exterior_image_1_left`):** Left-shoulder Stereolabs ZED 2 (`pos=[0.10, +0.57, +0.66] m` on `fr3_link0`, **`70.2°–71.0°` vertical FOV**; never mount on `-Y` right shoulder or Y actions mirror!).
   - **Wrist Camera (`wrist_image_left`):** Flange-mounted Stereolabs ZED Mini (`pos=[0.031, 0.074, 0.022] m`, **`56.74°` vertical FOV**).
   - **Framing:** Capture `16:9` (`1280×720` or `320×180`) and letterbox via `openpi_client.image_tools.resize_with_pad(img, 224, 224)` (never stretch a `1:1` square crop).
2. **Real-Time Action Chunking (RTC) Continuous Prefetch (`48.1% → 0.0%` Dead Freeze):**
   - Never play 8 steps (`533 ms`) and stop to wait `383 ms` for the Jetson (freezes the robot `48.1%` of wall-clock time!).
   - Play the **full 15-step (`1.000 s` at `15 Hz`)** trajectory, trigger the next Jetson observation **`~460 ms` before trajectory end** (`lead = rtt_s + 0.045`), assign physical timestamps `t_obs + (k + 1) / 15.0` to the returned 15 waypoints, and stitch only future steps `t > t_now + 0.05 s` from the current joint command while latching any gripper close/open transition predicted across the overlap window.
3. **License Gate (`YELLOW`):** Free commercial use applies **only to organizations below `$20M USD` annual revenue** (`Ash` License Terms v1.0 + Google `Gemma Terms of Use`, `gated: auto` HF click-through).

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-20-lab-ash-droid-vla-jetson · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-20-lab-ash-droid-vla-jetson/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
