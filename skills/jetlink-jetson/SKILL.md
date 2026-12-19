---
name: jetlink-jetson
description: "Lab-verified setup, JetPack 6.2.3 TensorRT 10.3 compatibility, power-mode ceilings, 0-swap memory limits, and numerical parity guardrails for zoompilot/jetlink v0.11.2 (MIT) on Jetson Orin Nano Super 8 GB."
metadata:
  author: robotikamagazine
  issue: "048"
  license: "MIT (zoompilot/jetlink + commaai/openpilot_driving_models)"
  repo: "https://github.com/zoompilot/jetlink"
  verified_version: "v0.11.2 (commit c4261f1, prebuilt jetlink-server-0.11.2-linux-aarch64.tar.gz)"
  verified_bench: "Jetson Orin Nano Super 8 GB (JetPack 6.2.3 L4T R36.5.2, CUDA 12.6, TensorRT 10.3.0.30, 0 MiB swap)"
  score: "8.4/10"
---

# Jetlink v0.11.2 on Jetson Orin Nano Super — Verified Coprocessor Playbook

Bench-verified on a stock **8 GB NVIDIA Jetson Orin Nano Super** running **JetPack 6.2.3** (`L4T R36.5.2`, `CUDA 12.6`, `TensorRT 10.3.0.30`, `Orin sm87`, `0 MiB` swap). Even though upstream `docs/jetson.md` lists `JetPack 6.2` as untested, the prebuilt `jetlink-server-0.11.2-linux-aarch64.tar.gz` binary loads `/lib/aarch64-linux-gnu/libnvinfer.so.10` directly with zero patches and serves openpilot driving models at `20 Hz` (`< 50 ms` budget) under `11 W`.

## Verified Bench Telemetry (2026-12-19, Jetson Orin Nano Super)

| Model / Mode | ONNX Size / Layers | Build Time & Peak RAM | Frame Latency (`mean` / `p50` / `p99` / `max`) | Over `50 ms` | Board `VDD_IN` | `verify_parity.py` (24f) |
| --- | --- | --- | --- | :---: | :---: | :---: |
| **Fairy Tale v1.1** (`be6030a8`, default, `MAXN_SUPER`) | `730.6 MB` / `2,179` | **`68.3 s`** (w/ timing cache) | `30.4` / **`29.6`** / `36.9` / `48.4 ms` (`401f`) | **`0 / 401`** | — | **14 / 14 PASS (`>= 0.99984`)** |
| **Impala v1.3** (`1c0b59d6`, `MAXN_SUPER`, local) | `728.7 MB` / `2,468` | `155.8 s` · **`6,738 MiB`** (`596 MiB` free) | `29.7` / **`30.6`** / `34.8` / `40.4 ms` (`601f`) | **`0 / 601`** | **`10.82 W`** (`11.88 W` peak) | 8 / 14 FAIL (see traps) |
| **Impala v1.3** (`MAXN_SUPER`, TCP loopback `20 Hz`) | `728.7 MB` / `2,468` | `0.6 s` cold preload (`730 MB` `.plan`) | **`30.48`** / `31.33` / `32.60` / `33.01 ms` (`390f`, `1.27 ms` jitter) | **`0 / 390`** | `11.7 W` (`99%` GPU, `53°C`) | — |
| **Impala v1.3** (`25W` mode, local `15 s`) | `728.7 MB` / `2,468` | — | `30.1` / `30.2` / `40.6` / `47.6 ms` (`301f`) | **`0 / 301`** | `10.74 W` (`11.67 W` peak) | — |
| **Impala v1.3** (`15W` mode, local `15 s`) | `728.7 MB` / `2,468` | — | `35.5` / `35.5` / `40.3` / **`50.5 ms`** (`252/301 > 35 ms`) | **`1 / 301` FAIL** | `9.25 W` (`9.74 W` peak) | — |
| **Lebowski Model** (`a501760a`, `MAXN_SUPER`, `0` swap) | `1,675.9 MB` / `3,139` | **`SIGKILL (-9)` @ `154.3 s`** (`7,340 MiB` peak, `50 MiB` left) | N/A (`NvMap error 12` OOM on `75.5 MB` alloc) | N/A | — | N/A |

- **TCP Wire Split (`Impala v1.3`, `20 Hz`, `--no-datagrams`):** `393 KB` up + `8 KB` down (`64 Mbit/s`), `mean 30.48 ms` E2E = `29.42 ms` server (`29.00 ms` GPU + `0.39 ms` queues) + `1.06 ms` TCP transport overhead (`p99-p50` jitter `1.27 ms`, `0` held, `0` lost).
- **Idle Jetson Draw:** `4.75–4.87 W` `VDD_IN` (`0.52 W` `VDD_CPU_GPU_CV`), `2,187 MiB` RAM used (`5,143 MiB` available, `0 MiB` swap).

## Sandbox Usage Without Mutating System Files

You do **not** need to run `install.sh` globally (which writes `/etc/jetlink`, systemd units, and offers to disable the desktop) just to benchmark or run `jetlink-server` on Jetson:

```bash
mkdir -p ~/robotika-lab/jetlink/cache && cd ~/robotika-lab/jetlink
git clone --depth 1 --branch v0.11.2 https://github.com/zoompilot/jetlink.git repo
curl -fsSL -O https://github.com/zoompilot/jetlink/releases/download/v0.11.2/jetlink-server-0.11.2-linux-aarch64.tar.gz
mkdir -p bin && tar -xzf jetlink-server-0.11.2-linux-aarch64.tar.gz -C bin
SBIN=./bin/jetlink-server-0.11.2-linux-aarch64/bin/jetlink-server

# 1. Verify TensorRT 10.3.0 detection on JetPack 6.2.3
$SBIN backends

# 2. Fetch and build default Fairy Tale Model v1.1 (ref be5faaedf153f7f1d1303d2b74f20b1b784605aa)
ONNX=$($SBIN models fetch be5faaedf153f7f1d1303d2b74f20b1b784605aa --cache ./cache)
$SBIN build "$ONNX" --cache ./cache --gpu-timing

# 3. Benchmark locally at 20 Hz (requires MAXN_SUPER or 25W)
sudo nvpmodel -m 2
$SBIN bench --seconds 30 --gpu-timing --cache ./cache

# 4. Serve over TCP (:5599) + Live Web Status UI (:5600)
$SBIN serve --listen --port 5599 --status-port 5600 --cache ./cache
```

## Hard Traps & Real Findings Caught on Jetson

1. **Never Run Openpilot Offload in `15W` Mode (`nvpmodel -m 0`):**
   Switching from `MAXN_SUPER` (`10.82 W`) to `15W` (`9.25 W`) saves only `1.57 W` while jumping mean latency from `29.7 ms` to `35.5 ms`, pushing `252/301` frames (`83.7%`) over `35 ms`, and breaching the `50 ms` openpilot cutoff (`50.5 ms` max).
2. **`1.64 GiB` Models (`Lebowski`) OOM-Kill on 0-Swap Desktop Jetsons:**
   Even `729 MB` `Impala v1.3` peaked at `6,738 MiB` (`596 MiB` free) during TensorRT compilation (`2,038 MB` workspace). `1,675.9 MB` `Lebowski` (`3,139` layers) hit `7,340 MiB` (`50 MiB` left), failed `NvMapMemAllocInternalTagged error 12` (`75,546,880`-byte `__mye531-consts`), and died with `SIGKILL (-9)` at `154.27 s`, leaving an orphaned `cache/engines/tmp*` directory. **Fix:** Stick to `~730 MB` models on 0-swap desktop Jetsons, or turn off the desktop (`desktop=off`) and enable swap before compiling `1.68 GB` models.
3. **Default `Fairy Tale v1.1` Passes `14/14` Parity; `Impala v1.3` Drifts on `8/14` Recurrent Heads:**
   Running `scripts/verify_parity.py` (`24` recurrent frames, `TensorRT 10.3.0 FP16` vs `onnxruntime 1.23.2` CPU) passed **every slice & column** on `Fairy Tale v1.1` (`plan 0.999988`, `lane_lines 0.999970`, `road_edges 0.999965`, `lead 0.999979`, `pose 0.999988`). On `Impala v1.3`, frame 0 passed overall (`0.999947`) except `meta` (`0.997613`), then FP16 recurrent state accumulated drift by frame 23 (`lane_lines_prob 0.992272`, `road_edges 0.994702` / `2.7422` max abs, `lane_lines 0.996215` / `2.3438` max abs, `pose 0.997859` / `1.8613` max abs).
4. **`bench_link.py --onnx` Requires `onnx` or `--spec`:**
   Stock Jetson Python lacks `onnx`/`tinygrad`, so `bench_link.py --onnx` fails with `RuntimeError: could not read model metadata`. **Fix:** Export the spec once via `jetlink-server spec model.onnx > spec.json` and pass `--spec spec.json` (only needs `numpy>=1.24`), or install `numpy>=1.24 onnx onnxruntime` into an isolated `--without-pip` venv (`python3.10-venv` is absent on stock JetPack 6.2.3).
5. **Status Web UI `HEAD /` Returns `404`:**
   `jetlink-server` on `--status-port 5600` serves HTML on `GET /` (`HTTP 200`) and live JSON SSE on `GET /events`, while `HEAD /` (`curl -I`) returns `404`. Use `GET` when scripting health checks.
6. **JetPack 7.2.2+ Needs the `-trt11` Tarball:**
   On JetPack `6.2.3` (`TensorRT 10.3`) and `7.2.0/7.2.1` (`TensorRT 10`), use `jetlink-server-0.11.2-linux-aarch64.tar.gz`. Only JetPack `7.2.2+` (`TensorRT 11`) uses `jetlink-server-0.11.2-linux-aarch64-trt11.tar.gz`.
7. **Physical Comma Required for Road Driving:**
   Standalone Jetson tests verify TensorRT compilation, latency, power, TCP wire link, Web UI, and ONNX parity; actual road actuation requires a **comma 3X or comma 4** running `zoompilot` or `StarPilot` over a USB 3 data cable + dedicated `25 W+` `12 V` DC supply (`5.5×2.5 mm`).

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-19-lab-jetlink-jetson · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-19-lab-jetlink-jetson/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
