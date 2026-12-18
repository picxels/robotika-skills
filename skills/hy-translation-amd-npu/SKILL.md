---
name: hy-translation-amd-xdna2-npu
description: Run Tencent Hy-MT3-1.8B-NPU2 (102 languages, Apache-2.0, 2.87 GB RAM) and Hy-MT2-1.8B-NPU2 (32K ctx) locally on AMD Ryzen AI XDNA 2 NPUs via ROCm FastFlowLM v1.0.16 with zero GPU wake (0% gfx_activity, 2.49-3.07 W IPU rail), Linux XRT memlock fix, and verified OpenAI translation prompts.
---

# Hy Translation on AMD XDNA 2 NPU (`FastFlowLM` + `Hy-MT3-1.8B-NPU2`)

Use this skill whenever an agent or developer needs **zero-GPU-wake, offline multilingual translation (`102` languages, `Apache-2.0`)** on **AMD Ryzen AI 300 / 400 / Strix Halo (`XDNA 2` / `aie2p` NPU)** using `ROCm/FastFlowLM v1.0.16` (`flm`).

## 1. Decision Gate & Measured Silicon Profile

- **License:** `100% Apache-2.0` (`FastFlowLM/Hy-MT3-1.8B-NPU2`, `FastFlowLM/Hy-MT2-1.8B-NPU2`, `tencent/Hy-MT3-1.8B`).
- **Default Model Pick (`hy-mt3-flash:1.8b` over `hy-mt2-flash:1.8b`):**
  - Identical **`1.55 GiB`** (`1,660 MB`) disk download and **`~44 tok/s`** NPU decode (`1,691–1,705 tok/s` prefill).
  - **`Hy-MT3-1.8B-NPU2` (`8K` ctx) uses `46%` less live RAM (`2.87 GB` vs `5.33 GB` RSS)** and loads **`36%` faster (`1.43 s` vs `2.23 s`)**.
  - Supports **102 languages** (`2/2` on Welsh & Swahili where `Hy-MT2` hallucinated `0/2`) and translates repeated blocks faithfully (`4/4` copies vs `1/4` truncation on `Hy-MT2`).
  - Reserve `hy-mt2-flash:1.8b` (`32,768` ctx, `5.33 GB` RSS) strictly for single-turn prompts exceeding `8,192` tokens.
- **Zero-GPU-Wake Proof (`amd-smi` on AMD Strix Halo `RyzenAI-npu5`, 8 columns):**
  - During sustained 468-token translation, XDNA 2 NPU (`apu_average_ipu_activity`) ran at **`86%–98%`** pulling **`2.49–3.07 W`** (`apu_average_ipu_power`, `54.5 GB/s` DRAM reads) while Radeon 8060S GPU (`gfx_activity`) remained **`0%`** (`0.12–0.87 W`) with **`+0.0000 GB` GTT delta** and **`0 B` swap**.

## 2. Five Mandatory Bench-Verified Guardrails

1. **Linux XRT `memlock` Gate (Silent Blocker):** Non-root Linux defaults to `ulimit -l 8192` (8 MB), causing `./flm validate` to fail (`[ERROR] Memlock limit is too low (8MB)`) and `xrt-smi examine` to abort with `mmap(...) failed (err=-11): Resource temporarily unavailable`. Wrap `flm` in `prlimit --memlock=unlimited` (or configure `/etc/security/limits.conf`: `* soft memlock unlimited` + `* hard memlock unlimited`) before running NPU inference.
2. **Default to `hy-mt3-flash:1.8b`:** `hy-mt2-flash:1.8b` allocates `5.33 GB` RSS (`32K` buffer), hallucinates languages outside its 33-language scope (Welsh/Swahili `0/2`), and truncates identical repeated paragraphs (`115` vs `461` completion tokens).
3. **Power Mode Tuning (`--pmode`):** On AC-plugged Strix Halo Linux, `--pmode powersaver` (`43.5 tok/s`, `2.9–3.0 W` IPU) and `--pmode turbo` (`44.5 tok/s`, `2.9–3.07 W` IPU) differ by `<3%`. Use `--pmode performance` (`44.62 tok/s` bench / `43.4–48.3 tok/s` live HTTP) as the clean default.
4. **Use the Exact Official Prompt Template (Full Language Names):** Send `Translate the following text into {target_lang}. Note that you should only output the translated result without any additional explanation:\n\n{source_text}` with `temperature=0.7, top_p=0.6, top_k=20` (single-turn, no system prompt). For HTML/code preservation, explicitly instruct `Preserve all HTML tags, class names, and inline code paths verbatim`.
5. **Audit Critical Safety Verbs in Target Language:** Even when HTML tags and `/dev/accel/accel0` paths stay `100%` intact, `Hy-MT3` drifted *"do not unplug"* to *"Schließen Sie ... nicht ab"* (*"do not lock"*) in our German HTML safety test; always human-spot-check hardware safety imperatives.

## 3. Copy-Paste Setup & OpenAI Loopback Server (Linux AMD XDNA 2)

```bash
# 1. Install portable FastFlowLM v1.0.16 in isolated directory (zero system mutation)
mkdir -p ~/hy-npu && cd ~/hy-npu
curl -fsSL -o flm.tar.gz https://github.com/ROCm/FastFlowLM/releases/download/v1.0.16/fastflowlm_1.0.16_linux.tar.gz
tar -xzf flm.tar.gz && rm flm.tar.gz

# 2. Validate 8-column XDNA 2 NPU with memlock unlocked
sudo prlimit --memlock=unlimited env HOME="$HOME" ./flm validate

# 3. Pull ungated Apache-2.0 Hy-MT3-1.8B-NPU2 (1.55 GiB) & benchmark
./flm pull hy-mt3-flash:1.8b
sudo prlimit --memlock=unlimited env HOME="$HOME" ./flm bench hy-mt3-flash:1.8b --pmode performance --bench-iterations 2

# 4. Serve OpenAI-compatible local translation endpoint (2.87 GB RAM, 0% GPU)
sudo prlimit --memlock=unlimited env HOME="$HOME" ./flm serve hy-mt3-flash:1.8b --port 52631 --pmode performance
```

```python
import urllib.request, json

payload = {
    "model": "hy-mt3-flash:1.8b",
    "messages": [{
        "role": "user",
        "content": (
            "Translate the following text into English. Note that you should only output "
            "the translated result without any additional explanation:\n\n"
            "小型エッジコンピュータに搭載されたNPUは、グラフィックボードを起動せずに技術文書を翻訳できます。"
        ),
    }],
    "temperature": 0.7,
    "max_tokens": 512,
}
req = urllib.request.Request(
    "http://127.0.0.1:52631/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=30) as r:
    print(json.loads(r.read())["choices"][0]["message"]["content"])
```

---
*Visual telemetry plates & full lab report: https://robotikamagazine.com/issues/2026-12-02-hy-translation-amd-npu · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-02-hy-translation-amd-npu/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
