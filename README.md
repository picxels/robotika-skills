# Robotika Skills — Hardware-Verified Local AI Playbooks

[![Robotika Magazine](https://img.shields.io/badge/Robotika%20Magazine-28%20Verified%20Skills-d62328?style=flat-square)](https://robotikamagazine.com/topics/lab-tested) [![RSS](https://img.shields.io/badge/RSS-Feed-0a0a0a?style=flat-square)](https://robotikamagazine.com/rss.xml)

Drop-in **`SKILL.md` engineering playbooks** from [**Robotika Magazine**](https://robotikamagazine.com) — every recipe is bench-tested on real local hardware (**AMD Strix Halo 128 GB ROCm**, **NVIDIA RTX 5090 32 GB**, and **NVIDIA Jetson Orin Nano Super 8 GB**) with exact install flags, crash fixes, memory footprints, and license firewalls.

## Quick Install (Claude Code, Antigravity, Cursor, Codex)

Install any skill directly via the `skills` CLI:

```bash
npx skills add picxels/robotika-skills
```

Or copy any individual `skills/<name>/SKILL.md` straight into your agent's skills directory (`.claude/skills/`, `.gemini/skills/`, `.codex/skills/`) or paste it directly into chat.

## Verified Playbook Catalog (28 Skills)

| Issue | Skill (`SKILL.md`) | Hardware Bench | Measured Speed / Notes | License Gate | Visual Proof & Reels |
| :--- | :--- | :--- | :--- | :--- | :--- |
| #039 | [MOLMO 3 4B](skills/molmo-3-3d-vision/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `12.97 s` cold load · `1.62–2.71 s` seg/normals/grasp · `5.22–32.82 s` `box3d` (`9.8–17.4 tok/s`) | 🟢 **`Apache-2.0`** code & weights (`allenai/Molmo3-4B`, `allenai/molmo3` — commercial-clear) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-04-molmo-3-3d-vision) |
| #038 | [TALKINGHEAD 169MB](skills/talkinghead-browser-avatar/SKILL.md) | RTX 5090 32 GB + Halo 128 GB | `RTX 5090`: **`2.6 ms/f` TRT** (`1.63 s` warm `10 s` clip!) · **`4.9 ms/f` CUDA** · **`11.6–14.6 ms/f` Full SPADE** (`4.7 s` dubbing) · `Halo ROCm`: **`30.9–40.8 ms/f`** (`12.3–13.5 s`) · `WebGPU`: **`299–380 ms/f`** | 🟢 **`Apache-2.0`** code & weights (`ampixa/talkinghead` — commercial-clear; carry AI-generated disclosure metadata) | [Report & Proof →](https://robotikamagazine.com/issues/2026-11-30-talkinghead-browser-avatar) |
| #037 | [DIFFUSERS.JS](skills/diffusers-js-webgpu/SKILL.md) | AMD Strix Halo (128 GB RDNA-3 WebGPU) | `DreamLite` **`3.75 s`** warm (`1024×1024`) · `Bonsai 1-bit` **`9.68 s`** (`512`) / **`18.93 s`** (`768`) · `Wan 2.1 1.3B` **`27.77 s`** (`9f`) / **`48.09 s`** (`17f`) | 🟡 **SDK & `Bonsai`/`Wan` = `Apache-2.0` (`MIT` `Kandinsky`); `DreamLite-mobile` = `CC BY-NC 4.0`** (verify per-checkpoint license before commercial apps) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-17-lab-diffusers-js-webgpu) |
| #036 | [LFM3-1.7B](skills/lfm3-1-7b-jetson-safety/SKILL.md) | Jetson Orin Nano Super (8 GB) | `QAD-Q4_0` `MAXN_SUPER`: **`61.04 tok/s`** (`+56.5%` vs Ollama `39.0`) · `25W`: `56.01` · `15W`: `37.61` · `Q8_0`: `42.04 tok/s` / **`1,973 pp`** | 🟢 **Liquid AI `LFM 1.0` Open License** (free commercial & offline robotics redistribution under license terms; ungated Hugging Face GGUFs) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-14-lfm3-1-7b-jetson-safety) |
| #035 | [DFLOW 2B](skills/dflow-2b/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `BF16` Eager **`90.8–104.5 s`** (`832×1216`, `50` steps) · `INT8 HIP` Compiled **`92.8 s`** (`-3.6%` vs `BF16` compiled `96.3 s`) · `INT8_WEIGHT_ONLY` `132.5 s` | 🟡 **`Apache-2.0` denoiser, `dflow` pkg & `dinac3_96` VAE** (`GPL-3.0` optional `comfyui/` nodes; **Gemma Terms of Use** on frozen `T5Gemma 2 270M` text encoder) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-17-lab-dflow-2b) |
| #034 | [WILOR vs HAMER](skills/wilor-hamer-hands/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `WiLoR FP16`: **`28.28 ms/h` (`9.11 fps`, `2.49×` vs FP32)** · **`HaMeR FP16` (Winner)**: **`30.17 ms/h` (`8.53 fps`, `2.05×`, `26.7 mm` jitter)** · `0.04–0.08 mm` FP16 drift | 🟡 **`HaMeR ViT-H` (`100% MIT` weights)** + `Apache-2.0` boxes (SAM 2 / GroundingDINO) + **Blender Rigify bone retarget** = **Commercial Winner** (🔴 never ship raw `MANO` mesh or `WiLoR` `CC-BY-NC-ND`/`AGPL` YOLO) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-16-lab-wilor-hamer-hands) |
| #033 | [MMAUDIO FOLEY](skills/mmaudio-foley/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `MMAudio`: **`6.65 s`** (`small`, `1.12× RT`) · **`8.36 s`** (`large_v2`, `0.90× RT`) · `HunyuanXL`: `69.2–112.0 s` (`0.05–0.11× RT`; `cudnn=False` DAC **`~60 s → 2.10 s`**, `28×`!) | 🔴 **`MMAudio` `CC BY-NC 4.0` weights** (MIT code — R&D/temp-track ONLY!) · 🟡 **`HunyuanXL` Tencent Community** (NA `<100M` MAU, **no EU/UK/KR**, `3/4` ROCm fails) · 🟢 **Licensed SFX libraries** for commercial client masters | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-16-lab-mmaudio-foley) |
| #032 | [COMFYUI SEAMLESS](skills/comfyui-seamless-tiling/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | 2-axis **`32.5–35.6 s`** (`2.15×` vs `15.5 s` std) · 1-axis **`21.2 s`** (`1.31×`) · VAE decode `3.02–3.53 s` · `#030` PBR **`8.8 ms`** | 🟢 **`GPL-3.0` Core** (`100% Apache-2.0` outputs on `Z-Image`/`Qwen-Image`/`FLUX.1 schnell`; 🟡 `FLUX.3 Klein` Kommunity `<$5M`) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-16-lab-comfyui-seamless-tiling) |
| #031 | [SANDFLOW DUST 9B](skills/sandflow-dust/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `9B int8`: **`18.0–18.2 tok/s`** ROCm (`4B`: `22.5 t/s`, `2B`: `41.6 t/s`) · `bwrap` exec **`0.62–0.99 s`** | 🔴 **CC BY-NC 4.0 Weights** (R&D ONLY!) · 🟢 **`Apache-2.0`** `comfyui-dust` + `sand3d 1.7.0` code | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-16-lab-sandflow-dust) |
| #030 | [COMFYUI PBR LAB](skills/comfyui-pbr-materials/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `3.41 ms` ROCm GPU (`1024px`, **`263.9×`** vs `900 ms` stock CPU) · `102.5 ms` `4K` GPU (`+13.23 s` serial PNG I/O!) | 🟢 **100% Apache-2.0** (+ offline `Three.js r170` & `fflate 0.8.2` **MIT**) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-07-comfyui-pbr-materials) |
| #029 | [CODE-ANY-SHAPE 4B](skills/code-any-shape-4b/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `10.2–51.0 s` CAD (`17.2 tok/s`) · `221.6 s` 6-DOF arm (`37K` tris) · `4.0–5.1 s` live edits (`5/5` CAD, `6/6` edits) | 🟢 **100% Apache-2.0** (`code-any-shape-4b` + `geofunc 1.0.1`) · 🟡 Omit optional `geofunc-extra-objects` (`GPL-2.0-or-later`) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-09-code-any-shape-4b) |
| #028 | [FASTFORKS 0.4.1](skills/fastforks-comfyui/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `7.0 ms` face · `9.1 ms` hand · `23–287 ms` depth/normals (`2.24×–5.27×` FP16 vs FP32) · `7.77 fps` video matte · `1.64 s` 49f RIFE | 🟢 `576/602` Commercial (`FASTFORKS_COMMERCIAL_ONLY=1`; use `MoGe-2` MIT & `DA-V2-S` Apache-2.0, skip `CC-BY-NC` `DA-V2-L`/`DA3-L`/`Metric3D`) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-11-fastforks-comfyui) |
| #027 | [COMFYUI-FLOWHMR](skills/flowhmr/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `82.2 s` static / `89.5 s` `Pi4 int=5` / `2.20 s` cached | 🔴 `SMPL-H` raw · 🟡 Retargeted | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-16-lab-flowhmr) |
| #026 | [INKLING-2-MINI](skills/inkling-2-mini/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `52.2 t/s` code (`n_max=3`); `33.8 t/s` prose | 🟢 100% Apache-2.0 | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-15-lab-inkling-2-mini) |
| #025 | [QUÉBÉCOIS VOICE AI](skills/quebecois-voice-ai/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `1.05× RT` (`0` clips); Stage 0 `102.7 s` once | 🟢 Apache-2.0 / MIT | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-15-lab-quebecois-voice-ai) |
| #024 | [LTX-2.5 REFINE](skills/ltx25-refine-details/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `23.1–23.8 s/f` (`2×`, `3.72×` sharp); `163.5 s/f` (`4K`) | 🟡 Gated HF (`LTX-2.5` + `Gemma 4`) | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-15-lab-ltx25-refine-details) |
| #023 | [LONGCAT AUDIODIT2](skills/longcat-audiodit2/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `0.34–0.96 s` (`20.1–30.06× RT`, `NAR dmdr`) | 🟢 100% MIT | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-11-longcat-audiodit2) |
| #022 | [PAINT A PLATE 1.12](skills/paint-a-plate-vfx/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `2.8–7.7 min` / `65f` `544p` (`1.69 L1` lock) | 🟡 Apache wrapper + 4 gated HF | [Report & Proof →](https://robotikamagazine.com/issues/2026-11-30-paint-a-plate-vfx) |
| #021 | [DIRECT3D-V3 1.1](skills/direct3d-v3/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `114.1 s` (`1024`) · `396.4 s` (`1536`, `3.75M` tris) | 🟢 100% MIT *(🟡 `VecShape`)* | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-14-lab-direct3d-v3) |
| #020 | [ACE MUSIC FLASH](skills/ace-music-flash/SKILL.md) | AMD Strix Halo (128 GB ROCm 10.0) | `49.05 s` (`45 s` song, `0.92× RT`); TTFA `31.6 s` | 🟡 `<$500K/yr` *(no `--sheetsage2`)* | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-14-lab-ace-music-flash) |
| #019 | [IDEOGRAM 4.6 DEV](skills/ideogram-4-6-dev/SKILL.md) | NVIDIA RTX 5090 (32 GB) | `6.03 s` (16:9) · `8.02 s` (3:4), `12` steps | 🟡 `<$1M` rev · No MaaS | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-11-ideogram-4-6-dev) |
| #018 | [LFM3-VL-2B](skills/lfm3-jetson/SKILL.md) | Jetson Orin Nano Super (8 GB) | `60.9 t/s` gen; `1,886 t/s` pp; `156–160 ms/f` | 🟢 Weights *(🟡 GPL FFmpeg)* | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-12-lab-lfm3-jetson) |
| #017 | [LFM3-VL-2B](skills/lfm3-halo/SKILL.md) | AMD Strix Halo (128 GB Vulkan) | `156.4 t/s` gen; `4,706 t/s` pp; `60–65 ms/f` MP4 | 🟢 Ungated Open | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-12-lab-lfm3-halo) |
| #015 | [KANDINSKY vs SEEDVR2](skills/upscalers/SKILL.md) | NVIDIA RTX 5090 (32 GB) | Kand `1.04–1.54 s` warm; SeedVR2 `0.37–2.92 s` | 🟢 MIT / Apache-2.0 | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-11-lab-upscalers) |
| #014 | [BUDGETLATENT](skills/budgetlatent/SKILL.md) | NVIDIA RTX 5090 (32 GB) | `0.82 s` (`50%` 4-step); `11.24 s` (`2.02×` Base) | 🟢 MIT / Apache-2.0 *(no `flux3`)* | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-11-lab-budgetlatent) |
| #013 | [SAGEATTENTION 2.2](skills/sageattention/SKILL.md) | NVIDIA RTX 5090 (32 GB) | `3.02×` kernel; `Wan 2.2` `-29.4%` (`-104.3 s`) | 🟢 Apache-2.0 | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-11-lab-sageattention) |
| #012 | [ANYFLOW 2.0](skills/anyflow2/SKILL.md) | NVIDIA RTX 5090 (32 GB) | `2.74 s` FLUX (`6.01×`); `37.1 s` H3 (`3.5×`) | 🟢 LoRA · 🔴 H3 Base | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-11-lab-anyflow2) |
| #011 | [LONGCAT AVATAR 1.6](skills/longcat/SKILL.md) | NVIDIA RTX 5090 (32 GB) | `71.7 s` (`6.3 s` w/ Sage); `~11.8 s/s` | 🟢 MIT / Apache-2.0 | [Report & Proof →](https://robotikamagazine.com/issues/2026-12-11-lab-longcat) |

## Read the Visual Breakdowns & Weekly Digest

- **Full Magazine (with side-by-side X-Ray plates & video reels):** https://robotikamagazine.com
- **Lab Tested Index:** https://robotikamagazine.com/topics/lab-tested
- **Machine Index (`llms.txt`):** https://robotikamagazine.com/llms.txt
- **RSS 2.0 Feed:** https://robotikamagazine.com/rss.xml

## License

All `SKILL.md` playbooks and helper scripts in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)). Individual AI models, weights, and custom nodes referenced inside each playbook remain governed by their respective upstream licenses (explicitly called out in each skill's License Gate).
