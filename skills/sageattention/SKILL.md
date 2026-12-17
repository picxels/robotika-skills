---
name: sageattention-2-blackwell-cuda13
description: Production build, verification, and ComfyUI deployment playbook for compiling SageAttention 2.2.0 natively for NVIDIA Blackwell sm_120 (RTX 5090) on PyTorch 2.14+cu130 in ~83 seconds using self-contained pip CUDA 13.0 wheels, the mandatory -std=c++20 setup.py patch, kernel crossover verification (0.26x -> 3.02x), DynamicVRAM tuning, and custom-node dependency pins.
license: MIT
metadata:
  source: https://robotikamagazine.com/issues/2026-12-11-lab-sageattention
  issue: "013"
  tested_on: "NVIDIA RTX 5090 (32 GB, Blackwell sm_120, driver 580.159.04) · PyTorch 2.14.1+cu130 · ComfyUI v0.45+ · Wan 2.2 14B & FLUX.1-dev"
---

# SageAttention 2.2.0 on Blackwell (`sm_120` · CUDA 13.0) — Production Playbook

Use this skill whenever compiling or deploying **[SageAttention 2.2.0](https://github.com/thu-ml/SageAttention)** on an **NVIDIA RTX 5090 (Blackwell `sm_120`)** running **PyTorch `2.14.1+cu130`** and **ComfyUI `v0.45.0+`** — without modifying system `/usr/local/cuda`.

---

## 1. Compatibility Gate & Expected Gains (Measured on RTX 5090)

- **Supported:** NVIDIA Blackwell (`sm_120`, RTX 5090 32 GB) on driver **`>= 580`** + PyTorch `2.14.1+cu130`. *(Do **not** run on AMD Strix Halo / ROCm or Jetson Orin `sm_87`.)*
- **Kernel Scaling (`bfloat16`, `HND` layout, vs. PyTorch SDPA):**
  - `N = 512–1,024`: SDPA wins (`0.017–0.046 ms`; SageAttention has `~0.04 ms` launch tax → `0.26×–0.82×`).
  - `N = 2,048 × 128`: **`1.59×`** (`0.131 → 0.082 ms`, `cos 0.99928`).
  - `N = 4,096 × 128` (`1024px` image DiT): **`2.47×`** (`0.476 → 0.193 ms`, `cos 0.99923`).
  - `N = 8,192 × 128` (`1536px` print DiT): **`2.92×`** (`1.870 → 0.639 ms`, `cos 0.99926`).
  - `N = 16,384 × 128` (video DiT): **`3.02×` peak** (`6.520 → 2.161 ms`, `cos 0.99922`).
  - `N = 32,768 × 128` (81-frame HD video DiT): **`2.94×`** (`22.189 → 7.538 ms`, **`-14.65 ms` per layer**, `cos 0.99922`).
- **Measured Real-World End-to-End Speedups & Fidelity (Identical Seeds):**
  - `FLUX.1-dev` `1024×1344` (28 steps): `16.84 s → 14.88 s` (**`-11.6%`**, **`38.55 dB`** PSNR, `MAE 1.24`, `93.2% <=3px`).
  - `FLUX.1-dev` `1536×1536` (28 steps): `31.54 s → 26.35 s` (**`-16.5%`**, **`28.84 dB`** PSNR, `MAE 2.62`).
  - `Wan 2.2 I2V 14B` `832×480` × `81 frames` (Dual High+Low, 20 steps): `354.65 s → 250.32 s` (**`-29.4%` / `104.3 s` saved**, `16.0 → 11.3 s/it` high-noise, **`30.20 dB` mean** across all 81 frames).
  - Full 17-app ComfyUI stack: `9%` to `58%` faster (`Wan Motion Transfer -51%`, `LongCat 1.6 -38%`, `LTX-2.5 -33%`, `FLUX 3 -58%`).

---

## 2. Exact 83-Second Build Recipe (Zero System CUDA Changes)

Prebuilt wheels fail on `torch 2.14+cu130` and system CUDA upgrades break adjacent CUDA 12.8 venvs. Build inside your active ComfyUI venv from four self-contained NVIDIA pip wheels:

```bash
# 0. Lock PyTorch so nothing downgrades 2.14.1+cu130
echo "torch==2.14.1+cu130" > torch-constraints.txt

# 1. Install exact CUDA 13.0 compiler wheels (--no-deps keeps torch untouched!)
pip install --no-deps \
  nvidia-cuda-nvcc==13.0.88 \
  nvidia-cuda-cccl==13.0.85 \
  nvidia-cuda-crt==13.0.88 \
  nvidia-nvvm==13.0.88 \
  wheel

# 2. Assemble self-contained local CUDA_HOME with required libcudart.so symlink
SITE=$(python -c 'import site; print(site.getsitepackages()[0])')
export CUDA_HOME=/workspace/cuda13-home
mkdir -p "$CUDA_HOME/lib64"
ln -sfn "$SITE/nvidia/cuda_nvcc/bin"     "$CUDA_HOME/bin"
ln -sfn "$SITE/nvidia/cuda_nvcc/include" "$CUDA_HOME/include"
ln -sfn "$SITE/nvidia/cuda_nvcc/nvvm"    "$CUDA_HOME/nvvm"
ln -sfn "$SITE/nvidia/cuda_runtime/lib/libcudart.so.13" "$CUDA_HOME/lib64/libcudart.so"

# 3. Clone SageAttention 2.2.0 and apply mandatory C++20 patch (required for torch 2.14 + CUDA 13 CCCL!)
git clone https://github.com/thu-ml/SageAttention.git /workspace/SageAttention
cd /workspace/SageAttention
sed -i 's/-std=c++17/-std=c++20/g' setup.py

# 4. Compile natively for Blackwell sm_120 only (~83 seconds with MAX_JOBS=8)
export PATH="$CUDA_HOME/bin:$PATH"
export NVCC_APPEND_FLAGS="-I$SITE/nvidia/cuda_cccl/include"
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=8
nice -n 19 pip install --no-build-isolation --no-deps .
```

---

## 3. Mandatory Post-Build Verification (10-Second Smoke Test)

Verify kernel speedup (`>= 2.2×` at `4,096 × 128`) and numerical cosine parity (`>= 0.999`) before launching ComfyUI:

```python
import torch
import torch.nn.functional as F
from sageattention import sageattn

for shape in [(1, 8, 1024, 64), (1, 8, 4096, 128), (1, 8, 16384, 128)]:
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        o_sage = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
        o_sdpa = F.scaled_dot_product_attention(q, k, v)
    torch.cuda.synchronize()
    cos = F.cosine_similarity(o_sage.flatten().float(), o_sdpa.flatten().float(), dim=0).item()
    assert cos >= 0.999, f"Unexpected cosine drop at {shape}: {cos}"
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(30):
        sageattn(q, k, v, tensor_layout="HND", is_causal=False)
    ev1.record()
    torch.cuda.synchronize()
    t_sage = ev0.elapsed_time(ev1) / 30
    ev0.record()
    for _ in range(30):
        F.scaled_dot_product_attention(q, k, v)
    ev1.record()
    torch.cuda.synchronize()
    t_sdpa = ev0.elapsed_time(ev1) / 30
    print(f"{shape}: cos={cos:.5f} | sdpa={t_sdpa:.3f}ms | sage={t_sage:.3f}ms | {t_sdpa/t_sage:.2f}x")
```

---

## 4. ComfyUI Launch & Production Guardrails

1. **Launch command & startup check:**
   ```bash
   python main.py --listen 0.0.0.0 --port 8188 --use-sage-attention
   ```
   Confirm stdout prints all three lines:
   - `pytorch version: 2.14.1+cu130`
   - `Using sage attention`
   - `DynamicVRAM support detected and enabled` (frees `+42` to `+44.7 GB` host RAM on heavy 81-frame Wan workflows)

2. **Three Custom-Node Dependency Pins (Prevent `cv2` & Torch Breakage):**
   When co-installing KJNodes, LivePortrait, VideoHelperSuite, LTXVideo, RMBG, PuLID, DepthAnything, or LongCat:
   - Always pass `-c torch-constraints.txt` on every `pip install -r requirements.txt`.
   - Align OpenCV wheels so `opencv-python` and `opencv-python-headless` never mix major versions:
     ```bash
     pip install --force-reinstall --no-deps opencv-python==4.11.0.86 opencv-python-headless==4.11.0.86
     ```
   - Pin **`numpy==1.26.4`** (required by LivePortrait) and **`protobuf==6.33.6`**.

3. **Harmless LongCat Video Avatar 1.6 Log Warning:**
   ComfyUI logs `Error running sage attention: Input tensors must be in dtype of torch.float16 or torch.bfloat16, using pytorch attention instead` **32 times** per clip during LongCat runs. Do **not** disable SageAttention — only FP32 audio-conditioning layers fall back while every BF16 video DiT layer remains accelerated (`115.4 s → 71.7 s`).
