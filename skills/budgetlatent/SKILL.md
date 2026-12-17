---
name: budgetlatent-flux2-klein
description: Production deployment and prompting playbook for BudgetLatent adaptive-token diffusion on Apache-2.0 FLUX.2-klein-4B (4-step Distilled and 50-step CFG 4.0 Base) — isolated Python 3.12 venv, mandatory CUDA allocator scrub (fixes 32.07 GB VRAM leak), verified --ckpt / --out / BP_GRID / --preview_px flags, --ref editing rules, and orphan-proof ComfyUI subprocess teardown.
license: MIT
metadata:
  source: https://robotikamagazine.com/issues/2026-12-11-lab-budgetlatent
  issue: "014"
  tested_on: "NVIDIA RTX 5090 (32 GB, Blackwell sm_120) · 54-render 1966 Star Trek x Vogue sweep + synchronized CUDA timings"
---

# BudgetLatent + FLUX.2-klein-4B — Production Playbook

Use this skill whenever installing, benchmarking, or integrating **[BudgetLatent](https://github.com/BudgetAny/BudgetLatent)** (MIT) with Black Forest Labs' ungated Apache-2.0 **FLUX.2-klein-4B** (distilled 4-step) or **FLUX.2-klein-base-4B** (50-step CFG 4.0) for adaptive-token image generation, `1536×1536` high-res square renders, or `--ref` image editing.

---

## 1. Model & Budget Routing Cheat Sheet (Measured on RTX 5090)

| Task | Model (`--ckpt` / `--family`) | Recommended Budget | Verified RTX 5090 Timing & VRAM |
| --- | --- | --- | --- |
| **Everyday `1024×1024` hero portraits & products** | `BudgetLatent-FLUX.2-klein-4B` (`flux2_distilled`) | **`0.50`** (`2,047` tok) | `0.82 s` eager / **`~0.32 s` `--fast`** · `14.3 GB` proc peak |
| **High-craft 50-step editorial (2× free lunch)** | `BudgetLatent-FLUX.2-klein-base-4B` (`flux2`) | **`0.50`** (`2,047` tok) | **`11.24 s`** vs `22.72 s` dense (**`2.02×` faster**, `21.96 dB`) |
| **Ultra-fast composition / lighting storyboards** | `flux2_distilled` or `flux2` | **`0.25`–`0.15`** (`1,024`–`613` tok) | Distilled `0.45–0.50 s` eager; Base `5.12–6.62 s` (**`3.4×–4.4×`** faster) |
| **Native `1536×1536` square print (`2.36 MP`)** | `flux2_distilled` + `BP_GRID=96 --preview_px 384` | **`0.50`** (`4,608` tok) | **`1.66 s`** eager vs `2.71 s` dense (**`1.64×`** faster) · `16.17 GB` alloc |
| **Wardrobe / prop image editing (`--ref`)** | `flux2_distilled` + `--ref 1024x1024.png` | **`0.50`** (`2,047` out + `4,096` ref) | **`25.97 dB`** vs `100%` edit (`MAE 7.07`) — preserves identity & scene |

---

## 2. Exact Isolated Install (Never Mix Into ComfyUI's Venv)

BudgetLatent pins `torch==2.9.1 torchvision==0.24.1` (`cu128`). Always isolate it in its own Python `3.12` virtual environment so host ComfyUI (`cu130` / custom SageAttention) stays untouched:

```bash
git clone https://github.com/BudgetAny/BudgetLatent.git /opt/budgetlatent/BudgetLatent
cd /opt/budgetlatent/BudgetLatent
uv venv --python 3.12 /opt/budgetlatent/venv
source /opt/budgetlatent/venv/bin/activate

pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

export HF_HOME=/opt/budgetlatent/hf
# Ungated Apache-2.0 Distilled (~24 GB lean with --skip_diffusers_transformer; ~31.5 GB full)
python scripts/fetch_weights.py --family flux2_distilled --budgetlatent --skip_diffusers_transformer

# Optional: add Apache-2.0 50-Step Base (~55.3 GB combined)
python scripts/fetch_weights.py --family flux2 --budgetlatent --skip_diffusers_transformer
```

> **License note:** `flux2` and `flux2_distilled` are ungated **Apache-2.0** (commercial-friendly, zero HF token needed). `flux3` / `flux3_distilled` in the same repo require accepting BFL's gated non-commercial FLUX Kommunity License.

---

## 3. Five Critical Guardrails (Prevent Silent Bugs & Crashes)

1. **MANDATORY CUDA allocator scrub (Blackwell / ComfyUI `32.07 GB` leak fix):**
   ComfyUI exports `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`. Inheriting it inside BudgetLatent doubles peak VRAM from **`14.9 GB` to `32.07 GB`**. Always launch with:
   ```bash
   env -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG
   ```
2. **MANDATORY `--ckpt` flag:**
   Always pass `--ckpt BudgetAny/BudgetLatent-FLUX.2-klein-4B` (or `BudgetAny/BudgetLatent-FLUX.2-klein-base-4B`). **Omitting `--ckpt` does NOT error** — `sample.py` silently runs vanilla FLUX.2-klein with all adaptive budget modules zeroed out!
3. **Output directory flag is `--out` (NOT `--out_dir`):**
   `sample.py` writes `p{idx:02d}_b{pct:03d}.png` (and `*_layout.png` when `--overlay` is passed) into `--out <dir>`.
4. **Square canvases only (`512–1536`, multiples of `128`) + mandatory `BP_GRID` & `--preview_px`:**
   - Set environment variable `BP_GRID=$((SIDE / 16))` (`32` for `512`, `48` for `768`, `64` for `1024`, `80` for `1280`, `96` for `1536`).
   - Always pass **`--preview_px $((SIDE / 4))`** for `flux2_distilled` (e.g. `384` for `1536×1536`) or **`--preview_px $((SIDE / 2))`** for `flux2` 50-step Base (`768` for `1536×1536`). Omitting `--preview_px` on non-1024 sizes crashes immediately.
5. **`--ref` editing input size rule:**
   Up to `10` reference images may be repeated via `--ref img1.png --ref img2.png`. The **first reference sets output resolution and MUST be exact `1024×1024` at `BP_GRID=64`** (references are never budgeted and stay at full `4,096` tokens).

---

## 4. Verified Copy-Paste Commands

### Standard `1024×1024` 4-Budget Sweep + Live Quadtree Overlays
```bash
env -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG \
  BP_GRID=64 HF_HOME=/opt/budgetlatent/hf \
  /opt/budgetlatent/venv/bin/python /opt/budgetlatent/BudgetLatent/scripts/inference/sample.py \
  --ckpt BudgetAny/BudgetLatent-FLUX.2-klein-4B \
  --family flux2_distilled \
  --prompts "High-fashion 1966 Vogue editorial portrait of an android captain in gold velvet before a dark starfield viewscreen" \
  --budget 1.0 0.5 0.25 0.15 --overlay --seed 1966 --out ./out_1024
```
*(Add `--fast` for persistent multi-image batches: compiles once for ~1 min, then samples at `~0.32 s` warm at `budget=0.50`.)*

### Native `1536×1536` High-Res Print (`BP_GRID=96 --preview_px 384`)
```bash
env -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG \
  BP_GRID=96 HF_HOME=/opt/budgetlatent/hf \
  /opt/budgetlatent/venv/bin/python /opt/budgetlatent/BudgetLatent/scripts/inference/sample.py \
  --ckpt BudgetAny/BudgetLatent-FLUX.2-klein-4B \
  --family flux2_distilled \
  --prompts "High-fashion 1966 Vogue editorial portrait of an android captain in gold velvet before a dark starfield viewscreen" \
  --budget 0.5 --preview_px 384 --overlay --seed 1536 --out ./out_1536
```

### Reference-Guided Wardrobe Edit (`--ref` at 50% Budget)
```bash
env -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_ALLOC_CONF -u CUBLAS_WORKSPACE_CONFIG \
  BP_GRID=64 HF_HOME=/opt/budgetlatent/hf \
  /opt/budgetlatent/venv/bin/python /opt/budgetlatent/BudgetLatent/scripts/inference/sample.py \
  --ckpt BudgetAny/BudgetLatent-FLUX.2-klein-4B \
  --family flux2_distilled \
  --ref ./input_1024x1024.png \
  --prompts "Keep the exact same subject, face, hair, and background, but change the blue tunic to gold velvet with a translucent amber visor" \
  --budget 0.5 --overlay --seed 1966 --out ./out_edit
```

---

## 5. Orphan-Proof ComfyUI Subprocess Wrapper Spec

When exposing BudgetLatent as a ComfyUI custom node (`BudgetLatentSample`):
1. Build a clean child `env` dict that explicitly strips `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_ALLOC_CONF`, and `CUBLAS_WORKSPACE_CONFIG`, and sets `HF_HOME` + `BP_GRID = str(side // 16)`.
2. Validate `side in (512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536)` and compute `preview_px = side // 4` (`flux2_distilled`) or `side // 2` (`flux2`).
3. Spawn with `subprocess.Popen(cmd, env=env, start_new_session=True)` and wrap cancellation / exceptions in a `finally:` block that sends `os.killpg(proc.pid, signal.SIGTERM)` → `proc.wait(timeout=5)` → `os.killpg(proc.pid, signal.SIGKILL)` so cancelled runs never leave a `15 GB` orphaned CUDA worker behind.
4. Return both `image` (`p00_b*.png`) and `layout_overlay` (`p00_b*_layout.png`) tensors so users can inspect the 4-tier Green/Amber/Blue/Purple quadtree directly in ComfyUI.
