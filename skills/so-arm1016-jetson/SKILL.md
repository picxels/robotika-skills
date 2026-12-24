---
name: so-arm1016-jetson
description: Lab-tested agafua/SO-ARM1016 (Apache-2.0) 6-DOF + gripper SO-101 upgrade & MuJoCo/Pinocchio simulation templates on Jetson Orin Nano Super (JetPack 6.2.3 ARM64), covering the mandatory `uv sync --python 3.12` CPython 3.15 fix, `0.000 mm` MJCF/URDF parity, 5-DOF vs 6-DOF wrist-yaw IK (`1% -> 96%`, `2.02 ms` p50), `MUJOCO_GL=egl` wrist-camera XML mount, and self-collision safety gating.
---

# SO-ARM1016 6-DOF Upgrade & Simulation Playbook (Issue #060)

Verified live on physical **Jetson Orin Nano Super (8 GB unified, JetPack `6.2.3` L4T `R36.5.2`, `MAXN_SUPER`, `0 B` swap, `7.15 W` `VDD_IN`)** against **`agafua/SO-ARM1016`** (`Apache-2.0`).

## 1. Mandatory `uv` Python 3.12 Install Fix (6.04 s, Zero Compilation)

- **Trap:** `simulation/pyproject.toml` sets `requires-python = ">=3.12"` with no upper bound. On `uv 0.14.0`, bare `uv sync` downloads `cpython-3.15.3-linux-aarch64-gnu` and fails compiling `cmeel-boost==1.90.0`:
  `CMake Error at CMakeLists.txt:42 (message): Python 3.15 not yet supported by numpy`
- **Verified Fix:** Always pin Python 3.12:
  ```bash
  cd SO-ARM1016/simulation
  uv sync --python 3.12
  ```
  Installs `mujoco==4.1.0`, `pin==4.1.0`, `meshcat==0.3.2`, `numpy==2.5.5`, `cmeel-boost==1.90.0` from prebuilt `aarch64` wheels in **`6.04 s`**.

## 2. Measured Cross-Solver Parity & Jetson Throughput

| Metric | Value |
| --- | --- |
| Total Mass (`so1016.xml` vs `so1016.urdf`) | **`1.035306 kg`** (`0.000000 kg` diff) |
| Joint Limits (`joint_1`..`joint_7`) | **`0.000000 rad`** diff |
| FK Parity (`202` poses × `9` frames incl. `grasp_frame` & `camera_board_link`) | **`0.000000 mm`** max pos / **`0.000004 deg`** max rot |
| MuJoCo `mj_step` (`500 Hz` `dt=0.002`) | **`30,329.2 steps/s`** (**`60.66×`** real-time, `32.97 us/step`) |
| Pinocchio FK + `computeFrameJacobian` | **`369,579.9 Hz`** (`2.71 us/call`) |
| 6-DOF Damped Least-Squares IK (`pin.ReferenceFrame.LOCAL`) | **`2.02 ms`** p50 solve (`96%` vs `1%` 5-DOF `joint_5=0`) |
| `MUJOCO_GL=egl` Offscreen `1280×720` Render | **`30.63 FPS`** (`255` frames in `8.33 s`) |
| `demo_urdf.py --no-browser` MeshCat (`:7000/static/`) | **`HTTP 200`**, **`151.11 MB` RSS** |
| `VDD_IN` Board Power (`ina3221` during 20K physics steps) | **`7.15–7.19 W`** (`0 B` swap, `3,720 MB` RAM avail) |

## 3. 5-DOF (`joint_5=0`) vs 6-DOF (`SO-ARM1016`) Reachability

- **100 collision-free wrist-yaw targets (`|joint_5| >= 0.35 rad`):** `5-DOF` (`joint_5` locked `0`) solved **`1%`** (`93.54 mm` p50 pos error, `39.89°` p95 rot error); `6-DOF` solved **`96%`** (`1.095 mm` p50 pos error, `0.012°` p50 rot error).
- **24 angled horizontal side-grasps (`±45°` az, `±40°` roll):** `5-DOF` **`0/24`** vs `6-DOF` **`8/24`**.
- **Pedestal target (`[0.0818, -0.1931, 0.2290] m`):** `5-DOF` stalled **`137.93 mm`** away (`1.27°`), `6-DOF` solved at **`0.88 mm` / `0.10°`** (`joint_5 = +74.2°`).

## 4. Mandatory Self-Collision, Headless GL & Wrist-Camera Guardrails

1. **Do NOT assume `demo_mujoco.py` or joint limits are collision-free:**
   - `demo_mujoco.py --headless --duration 5.0` outputs `max_ncon=2`, which is **`0` floor contacts** and **`114/2,500` self-collision steps** (`simplified_motor_2_collision <-> motor_holder_so101_wrist_collision`).
   - `so1016.xml` only excludes adjacent parent-child pairs; **`58.0%` (`1,160/2,000`)** of random valid joint poses self-collide up to **`61.446 mm`** (`wrist_pitch_SO1016_collision <-> wrist_roll_follower_so101_collision`). Always validate candidate poses with `mujoco.mj_collision` (`data.ncon == 0`).
2. **Headless Jetson rendering:** `glfw` and `osmesa` fail over SSH. Use `MUJOCO_GL=egl` and set `model.vis.global_.offwidth = 1280; model.vis.global_.offheight = 720` before `mujoco.Renderer(model, 720, 1280)` (default `scene.xml` offwidth is `640`).
3. **Mounted wrist camera (`camera_board_link`):** Local `+X` points toward `grasp_frame` (`[0.9686, 0.0436, -0.2448]`). Insert `<camera name="wrist_cam" pos="0.025 0 0" xyaxes="0 -1 0 0 0 1" fovy="70"/>` inside `camera_board_link`.
4. **Scope boundary:** CAD, URDF, MJCF, kinematics, IK, and collision hulls were verified in simulation; physical STS3215 assembly and payload stall torque were not hardware-tested here.

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-24-lab-so-arm1016-jetson · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-24-lab-so-arm1016-jetson/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
