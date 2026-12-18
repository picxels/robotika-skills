---
name: molmo3-4b-rocm-spatial-3d
description: Run AllenAI Molmo3-4B (Apache-2.0) on AMD Strix Halo ROCm 10.0 (or NVIDIA CUDA) for metric depth, surface normals, 2D pointing, segmentation masks, grasp affordances, and street/room 3D bounding boxes — including the transformers 5.27+ use_kernels=False ROCm fix, single-target PCB prompt rule, and PyAV multi-image video workaround.
---

# AllenAI `Molmo3-4B` (`Apache-2.0`) — Spatial 3D, Depth & Grounding Skill

Use this skill whenever an agent or robotics developer needs **open-weight single-camera spatial grounding** (`allenai/Molmo3-4B`, **`Apache-2.0`**, `19.52 GB` disk / `9.75 GB` `bfloat16` VRAM) for **metric depth, surface normals, pixel segmentation masks, robot grasp affordances, and meter-scale 3D bounding boxes**.

## 1. Bench Telemetry (Verified on AMD Strix Halo `ROCm 10.0`)

- **Test Bench:** AMD Ryzen AI MAX+ 395 (Strix Halo, Radeon `8060S` `gfx1151`), `PyTorch 2.13.0+rocm10.0.0`, `transformers 5.27.1`, `dtype=torch.bfloat16`, `0 B` swap, **`+0.0000 GB` post-exit GTT leak**.
- **Load & Footprint:** `12.97 s` cold load; `+10.69 GB` ΔGTT (`9.7525 GB` `torch_alloc`, `10.5361 GB` `torch_reserved`, `9.8321 GB` peak `torch_alloc`).
- **Generation Throughput (`8` crops vs `24` crops):**
  - **2D pointing (`pcb_single_*`, `24` crops):** `2.51–3.89 s` per prompt (`4.37–8.39 tok/s`, `17–23` tokens).
  - **Segmentation (`coffee`, `bus`, `android`, `jetson_rig`, `8` crops):** `1.62–2.54 s` (`10.0–11.7 tok/s`); `24`-crop PCB segmentation: `6.00 s`.
  - **Surface normals & metric depth (`8` crops):** `2.44–5.35 s` (`12.3–16.6 tok/s`).
  - **3D bounding boxes (`8` crops):** `8.92–9.56 s` (indoor/2-object scenes) up to `32.82 s` (`5`-object street scene, `321` tokens, `9.78 tok/s`); passing known camera FOV (`vfov=36.00 and hfov=55.00.`) cut `coffee` 3D box latency from `8.92 s` (`8` crops) / `7.81 s` (`24` crops) to **`5.22 s`** (`17.42 tok/s`).

## 2. Five Mandatory Bench-Verified Guardrails

1. **Pass `use_kernels=False` on `transformers 5.27+` ROCm:** Stock `AutoModelForImageTextToText.from_pretrained("allenai/Molmo3-4B", dtype=torch.bfloat16, device_map="auto")` crashes immediately on AMD ROCm with `ValueError: Kernels are not available. Please install a compatible version (0.19.1 <= version < 0.20.0)`. Always pass **`use_kernels=False`**.
2. **Use Single-Target Prompts on Dense Hardware (`24` crops) to Prevent Token-Cap Loops:** Asking `"Point to the USB ports, Ethernet port, and GPIO pins..."` in one turn caused Molmo3 to enumerate 22+ individual GPIO pins until hitting `max_new_tokens=256` (`41.17 s`), which triggered `_drop_cut_off_tag` and returned `[]` (zero points). Asking one target per turn (`"Point to the Ethernet port."`, `"Point to the USB ports."`, `"Point to the center of the GPIO header."`) completed in **`2.51–3.89 s`** with exact hits. (Caveat: on top-down Raspberry Pi 4 PCBs, `"main Broadcom processor chip"` still clicked the adjacent silver Wi-Fi RF shield can instead of the bare BCM2711 die.)
3. **Trust `box3d` Sizes Only at Room / Street Scale — Never Macro Electronics:** On `bus.jpg`, `box3d` nailed `2.73 × 2.93 × 6.30 m` (`9.40 m`) for the bus and `0.53 × 1.85 × 0.63 m` (`5.69–6.03 m`) for standing pedestrians. On macro close-ups, `box3d` hallucinates large room-scale dimensions: the top-down `85 × 56 mm` RPi4 PCB returned **`3.19 × 0.10 × 4.39 m` at `7.32 m`**, the `100 × 79 mm` Jetson Orin Nano returned **`0.22 × 0.08 × 0.23 m` at `1.12 m`**, and the espresso cup returned **`0.40 × 0.30 × 0.44 m` at `1.07 m`**. Use **`points_3d`**, **`points_normal`**, **`segmentation`**, and **`points`** for macro work (`0.47 m` spoon, `0.67 m` Jetson fan).
4. **Work Around Missing `torchcodec` Video Decoding with PyAV Multi-Image Frames:** Passing `{"type": "video", "url": ...}` on `PyTorch 2.13+rocm10.0` + `torchvision 0.26.0` raises `ImportError: 'torchcodec' is not installed`. Decode `4–16` evenly spaced frames via `av` (`PyAV`) or `cv2` and pass them as multi-image `{"type": "image"}` entries (`2.90 s` on `4` penguin frames).
5. **Avoid Packing 3+ Unrelated Targets in One `points3d` / `pointsn` Turn:** Multi-entity prompts can swap label-to-point expectations (`astronaut.png` placed `0.97 m` on the chest mission patch and `0.78 m` on the foreground helmet visor) or emit unlabeled extra points (`pointsn` returned `label: null` across `8` points). Keep `points_3d` / `points_normal` queries focused (`1–2` targets) or pass explicit `{"type": "points", "coordinates": [...]}` inputs (`3.59 s` for 4 exact street depths).

## 3. Verified Minimal Python Runner (AMD Halo ROCm & CUDA)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.image_utils import load_image

model_id = "allenai/Molmo3-4B"
processor = AutoProcessor.from_pretrained(model_id, max_crops=24)  # 8 default, 24 for dense PCBs
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="cuda:0",
    use_kernels=False,  # Mandatory on transformers 5.27+ ROCm
)

def run_molmo3(image_path: str, prompt: str, max_new_tokens: int = 256):
    image = load_image(image_path)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt", processor_kwargs={"return_metadata": True},
    )
    video_metadata = inputs.pop("video_metadata", None)
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, return_dict_in_generate=True)
    ids = out.sequences[:, inputs["input_ids"].shape[1]:]
    elements = processor.post_process_grounding(
        ids, out.grounding, inputs,
        target_sizes=[[(image.height, image.width)]],
        video_metadata=video_metadata,
    )[0]
    return processor.decode(ids[0], skip_special_tokens=True), elements
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-04-molmo-3-3d-vision · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-04-molmo-3-3d-vision/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
