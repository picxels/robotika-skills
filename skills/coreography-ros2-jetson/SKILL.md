---
name: coreography-ros2-jetson
description: Lab-tested bgfxc4/coreography (WTFPL) ROS 2 Jazzy+ CPU core-pinning component container on 6-core Jetson Orin Nano Super (JetPack 6.2.3 via ros:jazzy-ros-base Docker), delivering 15 us p99 200 Hz control jitter (40x tighter than component_container_isolated, 1,679x tighter than stock ST), 66.3x faster 1080p zero-copy IPC, Fast DDS & constructor thread affinity, and non-hanging backward_ros crash forensics.
---

# coreography ROS 2 Jazzy+ CPU Core-Pinning Container on Jetson Orin Nano Super (Issue #059)

Verified live on physical **Jetson Orin Nano Super (8 GB unified, 6-core ARM Cortex-A78AE @ `1728 MHz` max, 2× 3-core L3 clusters `0-2` & `3-5`, JetPack `6.2.3` L4T `R36.5.2`, `MAXN_SUPER`, `0 B` swap)** using **`ros:jazzy-ros-base` Docker + `rmw_fastrtps_cpp`**.

## 1. Build & Footprint (Zero Host Mutation)

- **Source:** `https://github.com/bgfxc4/coreography` (`WTFPL` license — container + `coreography_monitor` Foxglove extension)
- **Why Docker on JetPack 6.2.3:** `coreography` uses `rclcpp::experimental::executors::EventsExecutor`, which requires **ROS 2 Jazzy or newer** (absent in ROS 2 Humble on Ubuntu 22.04).
- **Compiled Binary:** `colcon build --packages-select coreography --parallel-workers 3` builds in **`19.3 s`** (`Release`, GNU `13.3.0`, `-mcpu=native`), yielding a **`423 KB`** binary (`~38 MB` runtime RSS).
- **Foxglove Extension (`coreography_monitor`):** `npm ci && npm test` on Node `v22.24.0` passed **`10/10` unit tests in `139 ms`**.

## 2. Measured 200 Hz Control Loop Jitter (`5.0 ms` Period + `28 ms` @ `20 Hz` Perception)

| Container Configuration | External Load | `p50` Jitter | `p95` Jitter | `p99` Jitter | Max Spike | `>1 ms` / `>5 ms` | Cores Used |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `component_container` (ST) | None (clean) | `16 us` | `24.320 ms` | **`25.180 ms`** | `26.485 ms` | `650` / `351` | `0-5` |
| `component_container_mt` | 4 threads (`0-5`) | `22 us` | `2.029 ms` | **`9.060 ms`** | `19.001 ms` | `173` / `82` | `0-5` |
| `component_container_isolated` | 8 threads (`0-5`) | `2 us` | `0.046 ms` | **`0.595 ms`** | `7.442 ms` | `27` / `13` | `0,1,2,3` |
| **`coreography` (`events` on `[5]`)** | 8 threads (`0-5`) | **`1 us`** | **`0.005 ms`** | **`0.015 ms`** | **`0.678 ms`** | **`0` / `0`** | **`5` only** |
| `coreography` (`events` on `[5]`) | 8 threads (`taskset 0-3`) | `1 us` | `0.022 ms` | `0.040 ms` | `1.309 ms` | `5` / `0` | `5` only |
| `coreography` (`events` on `[5]`) | 4 threads (`taskset 0-3`) | `1 us` | `0.022 ms` | `0.068 ms` | `5.203 ms` *(1 blip)* | `11` / `1` | `5` only |

- **Power & Swap (`tegrastats --interval 500`, 242 samples across full suite):** `VDD_IN` min **`5.79 W`**, mean **`7.57 W`**, max **`9.67 W`**, `SWAP` **`0 MB`**.

## 3. Cross-Executor `1080p` RGB Zero-Copy IPC (`6.22 MB` @ `30 Hz` = `186.6 MB/s`, Core `4` → Core `5`)

| Mode (`use_intra_process_comms`, `std::unique_ptr`) | `p50` Delivery | `p95` | `p99` | Same Heap Ptr | Combined CPU (`/diagnostics/coreography`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `false` (Fast DDS loopback) | `2,480.3 us` | `2,563.7 us` | `2,597.0 us` | `0 / 270` (`0%`) | `9.0%` (`cam_pub 4.7%` + `vis_sub 4.3%`) |
| **`true` (Zero-copy pointer)** | **`37.4 us`** (**`66.3x`**) | **`52.7 us`** | **`59.2 us`** | **`270 / 270` (`100%`)** | **`1.7%`** (`cam_pub 1.7%` + `vis_sub 0.0%`, **`5.3x` lower**) |

*(Note: At `640x480` `921.6 KB`, `ipc_on` hit `8.8 us` vs `490.8 us` `55.8x`, though glibc recycled small buffer addresses so pointer equality alone is misleading below `~1 MB`.)*

## 4. Verified Thread Pinning, Constructor Tracking & Crash Forensics

- **23/23 Process Threads Verified (`Cpus_allowed_list` & `/diagnostics/coreography`):**
  - `process_cpu_ids: [0]` pinned `coreography`, `coreography-ust`, `dds.shm.wdog`, `dds.shm.7411`, `dds.shm.7000`, `dds.ev.0` to **`0`**.
  - `dds_cpu_ids` (`udp: [1]`, `async: [1]`) pinned `dds.udp.7410`, `dds.udp.7400`, `dds.udp.7411`, `dds.udp.7000`, `dds.asyn.0.0` to **`1`**.
  - Constructor-spawned `sensor_io` thread inside `HeavyPerceptionNode` automatically inherited `cpus_allowed: 2-3` and was labeled `executor: perception`, `node: heavy_perception` (`5.0%` + `33.0%` = `38.0%` executor total).
- **Fault Attribution & Offline `backward_ros` Proof:**
  - Missing library (`libdoes_not_exist.so`) / bad plugin class: immediate exit **`RC=1`** before any executor starts.
  - Constructor exception: `[FATAL] [coreography]: Node fault_injector (...) threw in its constructor: ...` (**`RC=1`**).
  - Callback exception: `[FATAL] [coreography]: Executor lidar_exec (nodes: fault_injector) crashed: ...` + 12-frame trace (**`RC=134`**).
  - `SIGSEGV` with `DEBUGINFOD_URLS="https://debuginfod.ubuntu.com"` set: `unsetenv("DEBUGINFOD_URLS")` prevented `libdw` hang; printed frame `#0` in `libbench_components.so` and exited in **`< 2 s`** (**`RC=139`**).

## 5. Mandatory Production Guardrails

1. **Never set `name=` or `namespace=` on the `coreography` node in launch files:** Global ROS arguments propagate to every loaded component node and rename all of them. Keep node parameters in separate YAML files under each node's own name (`--params-file coreo.yaml --params-file node_params.yaml`).
2. **Pair `cpu_ids` with `isolcpus` / `taskset` for true tail-latency protection:** `sched_setaffinity` only controls `coreography`'s own threads; without `/boot/extlinux/extlinux.conf` `isolcpus=domain,managed_irq,4-5 irqaffinity=0-3` (or `taskset -c 0-3` on Foxglove/`ros2 bag record`), rare `1.31–5.20 ms` OS/interrupt blips still occur.
3. **Expect a `1.0 s` executor startup delay & 15-char thread names:** `coreography.cpp:160` calls `sleep(1)` per executor thread before `spin()`, `pthread_setname_np` truncates executor names at `15` chars, `multithreaded` thread count cannot yet be configured in YAML, and any segfault in one node exits the shared container process.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-23-lab-coreography-ros2-jetson · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-23-lab-coreography-ros2-jetson/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
