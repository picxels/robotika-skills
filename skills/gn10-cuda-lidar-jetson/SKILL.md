---
name: gn10-cuda-lidar-jetson
description: Build, configure, and run gn10-pointcloud-localization (v1.4.1, Apache-2.0) — CUDA 3D Texture Memory (tex3D) odometry-free LiDAR localization — on NVIDIA Jetson Orin Nano Super (JetPack 6.2.3, CUDA 12.6, sm_87) via isolated ROS 2 Humble Docker, including the mandatory 0.185 cost threshold and full-yaw kidnap recovery fixes.
---

# gn10 CUDA `tex3D` LiDAR Localization — Jetson Orin Nano Super Skill

Use this skill whenever an agent or robotics developer needs **real-time, wheel-odometry-free 3-DoF `(x, y, yaw)` 3D LiDAR-IMU localization** (`gn10-pointcloud-localization` `v1.4.1`, `Apache-2.0`) running inside **20 ms (50 Hz)** at **~6.2 W** total board power on **NVIDIA Jetson Orin Nano Super (`8 GB`, JetPack `6.2.3`, CUDA `12.6.68`, `sm_87`)**.

## 1. Decision Gate, Legal Status & Measured Telemetry

- **License (`Apache-2.0`):** `tmcit-ararobo-2026a/gn10-pointcloud-localization` (`v1.4.1`) is clean **`Apache-2.0`** (safe for commercial robotics).
- **Repo Warning (Do NOT Use WIP Sibling):** The README points to `aiba-gento/gn10-edf-localization` for general 6-DoF work, but as of our test it **fails `colcon build`** (`gn10_edf_matcherConfig.cmake` not found because `package.xml` omits `<depend>gn10_edf_matcher</depend>` and `CMakeLists.txt` lacks `ament_export_targets`). Use **`tmcit-ararobo-2026a/gn10-pointcloud-localization`** (`v1.4.1`).
- **Measured `microbench_esdf_lookup` (`240×260×104` grid @ `0.05 m`, `6,489,600` voxels, `MAXN_SUPER`):**
  - `Local_Fine_5x5x5` (`K=125, N=2146`): `tex3D` **`0.1394 ms`** vs `Global 8-fetch` `0.3083 ms` (`2.21×`) vs `Analytic SDF` `0.7633 ms` (`5.48×`) vs `CPU OpenMP (6c)` `2.09 ms` (`15.0×`).
  - `Local_Coarse_Voxelized` (`K=1859, N=1073`): `tex3D` **`0.4576 ms`** vs `Global 8-fetch` `0.9581 ms` (`2.09×`) vs `CPU OpenMP` `13.88 ms` (`30.3×`) — and **`3.06×` faster** than `RawDense` (`N=4013`, `1.4017 ms`).
  - `Global_Search_Full_Yaw` (`K=29484, N=1073`): `tex3D` **`8.6842 ms`** (`14.11 ms` in `15W`) vs `Global 8-fetch` `15.27 ms` (`1.76×`) vs `Analytic SDF` `44.49 ms` (`5.12×`) vs `CPU OpenMP` `171.58 ms` (`19.8×`).
- **Measured 50 Hz End-to-End ROS 2 Simulation (`490` steady frames on `nhk2026_map.json`, `6/6` `ctest` pass in `1.13 s`):**
  - **`MAXN_SUPER` (`nvpmodel -m 2`):** **`14.238 ms`** mean (`14.040 ms` p50, **`16.063 ms` p95**, `16.581 ms` max — 100% under `20 ms`), **`6.15 W`** mean / `7.23 W` peak `VDD_IN`, `32.8%` mean `GR3D_FREQ`, **`2,667 MB`** max RAM (`0 MB` swap), **`3.4–3.6 mm`** XY RMSE, **`4,521 B/frame`** D2H transfer.
  - **`15W` (`nvpmodel -m 0`):** **`13.305 ms`** mean (`14.783 ms` p95, `23.927 ms` max spike), **`6.66 W`** mean / `8.88 W` peak `VDD_IN`, `3,412 MB` max RAM (`0 MB` swap), **`3.5 mm`** XY RMSE.
  - **Offline Map Pipeline:** `json_map_to_pcd.py` (`0.358 s`, `31,608` pts) → `pcd_to_esdf_converter` (`2.182 s`, `220×240×84`, **`17 MB`** `.esdf`) → `esdf_to_costmap` (`52 KB` `220×240` Nav2 `.pgm`).

## 2. Five Mandatory Bench-Verified Guardrails

1. **Containerize ROS 2 Humble on JetPack 6.2.3 With Explicit NVIDIA Env Vars:** If host Ubuntu 22.04 lacks `/opt/ros/humble`, run `ros:humble-ros-base-jammy` with `--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all -v /usr/local/cuda-12.6:/usr/local/cuda-12.6:ro`. Without `NVIDIA_VISIBLE_DEVICES=all`, `/dev/nvhost-gpu` is NOT mounted inside the container. Fix `PATH` cleanly in `Dockerfile` (do not break `/ros_entrypoint.sh`'s `dirname` call) and build with `--parallel-workers 2 -DCMAKE_CUDA_ARCHITECTURES=87 -DBUILD_BENCHMARKS=ON`.
2. **Never Use `set -u` When Sourcing `/opt/ros/humble/setup.bash`:** ROS 2 Humble's `setup.bash` triggers `AMENT_TRACE_SETUP_FILES: unbound variable` under `set -euo pipefail`. Use `set -eo pipefail`.
3. **CRITICAL SAFETY FIX — Override Stock `cost_threshold_3d: 0.230` to `0.185`:** Stock `config/common_params.yaml` sets `matching_params.cost_threshold_3d: 0.230` without a minimum `inlier_ratio` check. On symmetric arenas, a kidnapped robot landing across the field scored `0.218–0.222 m` with only **`8.9–10.2%` wall inliers**, staying stuck in `TRACKING` across **`231` consecutive false poses**. Tightening `cost_threshold_3d: 0.185` (the C++ default inside `localization_node.cpp`) dropped false kidnap poses from **`231 -> 0`**.
4. **Widen `global_search.recovery_yaw_diff` From `0.40` to `3.1415` for Kidnap/Spinout Recovery:** Stock `common_params.yaml` restricts Global Search to `±0.40 rad` (`±23°`) for 10 seconds after losing track. If a robot suffers a large-angle kidnap (`-2.20 rad`) without matching IMU rotation, Global Search refuses all Top-4 candidates for 10 seconds. Setting `recovery_yaw_diff: 3.1415` enabled full `360°` recovery in **`68.58 ms`** (`cost: 0.0375`, `6,594` inliers, **`4.1 mm`** post-recovery RMSE).
5. **Do Not Use `ros2 launch ... --ros-args -p`:** `ros2 launch` rejects `--ros-args -p`; pass an overlay YAML via `localization_params_file:=/path/to/hardened_params.yaml`.

## 3. Copy-Paste Verified Build & Hardened Config (Jetson Orin Nano Super)

```bash
# 1. Build isolated ROS 2 Humble + CUDA 12.6 Docker image (zero host JetPack mutation)
mkdir -p ~/gn10_lab && cd ~/gn10_lab
git clone --depth 1 https://github.com/tmcit-ararobo-2026a/gn10-pointcloud-localization.git
mkdir -p ros2_ws/src && ln -sfn ../../gn10-pointcloud-localization ros2_ws/src/gn10_pointcloud_localization

cat << 'EOF' > Dockerfile
FROM ros:humble-ros-base-jammy
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git python3-pip \
    libeigen3-dev nlohmann-json3-dev libpcl-dev libopenmpi-dev \
    ros-humble-pcl-conversions ros-humble-rosbag2-storage-mcap \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda-12.6/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:/usr/lib/aarch64-linux-gnu/tegra
EOF
sudo docker build -t gn10-jetson:humble .

# 2. Hardened override YAML (fixes 0.230 kidnap trap + 0.40 rad yaw lock)
cat << 'EOF' > hardened_params.yaml
/**:
  ros__parameters:
    matching_params:
      cost_threshold: 0.185
      cost_threshold_3d: 0.185
    global_search:
      recovery_yaw_diff: 3.1415
    initial_pose:
      use_for_local_search: false
EOF

# 3. Compile sm_87 + benchmarks and run all 6 ctest suites
sudo docker run --rm --runtime nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /usr/local/cuda-12.6:/usr/local/cuda-12.6:ro \
  -v "$PWD":/work -w /work/ros2_ws gn10-jetson:humble bash -c '
    set -eo pipefail
    source /opt/ros/humble/setup.bash
    colcon build --parallel-workers 2 --cmake-args \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87 -DBUILD_BENCHMARKS=ON
    source install/setup.bash
    ctest --test-dir build/gn10_pointcloud_localization --output-on-failure -V
    /work/ros2_ws/build/gn10_pointcloud_localization/microbench_esdf_lookup \
      --map /work/gn10-pointcloud-localization/map/nhk2026_map.json --include-cpu
  '

# 4. Launch with hardened thresholds
# ros2 launch gn10_pointcloud_localization localization.launch.py \
#   lidar_2d:=false localization_params_file:=/work/hardened_params.yaml
```

## 4. Reference Sources

- Official Repository (`v1.4.1`, `Apache-2.0`): https://github.com/tmcit-ararobo-2026a/gn10-pointcloud-localization
- WIP 6-DoF Sibling (note current `colcon` build break): https://github.com/aiba-gento/gn10-edf-localization

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-18-lab-gn10-cuda-lidar-jetson · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-18-lab-gn10-cuda-lidar-jetson/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
