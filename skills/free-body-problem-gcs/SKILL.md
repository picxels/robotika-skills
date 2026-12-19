---
name: free-body-problem-gcs
description: "Lab-verified setup, headless/desktop OpenGL launch, dual-ArduCopter SITL testing, and MCP safety-gate playbook for lazy-iframe/freebodyproblem v0.9.5 (Apache-2.0)."
metadata:
  author: robotikamagazine
  issue: "045"
  license: Apache-2.0
  repo: https://github.com/lazy-iframe/freebodyproblem
  verified_version: "0.9.5"
  verified_bench: "AMD Strix Halo (128 GB, Debian 13 trixie, Xvfb 1600x900 + Mesa 25.0.7 + Radeon 8060S VA-API)"
  score: "8.5/10"
---

# Free Body Problem v0.9.5 — Verified GCS & MCP Playbook

Minimalist C++20 Dear ImGui ground control station (`4.57 MB` `.deb`, `17 MB` unpacked, `Apache-2.0`) for **ArduPilot** and **PX4** with a built-in Streamable-HTTP MCP server (`127.0.0.1:8737/mcp`) and stdio bridge (`freebodyproblem-mcp`).

## Verified Bench Telemetry (2026-12-19, Dual ArduCopter V4.7.3 SITL)

- **Memory & footprint:** `281 MB` (`287,920 KB`) RSS with `2` live SITL vehicles + 3D SRTM terrain + Esri tiles (`0 B` swap, `+0.0000 GB` post-exit leak).
- **MCP HTTP latency (`100` consecutive `get_telemetry` calls):** `min 0.10 ms`, `p50 0.15 ms`, `p95 0.59 ms`, `max 1.23 ms`.
- **Stdio bridge (`freebodyproblem-mcp`):** `2.66 ms` cold spawn + `initialize` + `list_vehicles`.
- **Kinetic command ACKs (`GUIDED`, `arm`, `takeoff`, `start_mission`, `RTL`):** `53.7–111.4 ms` round-trip.
- **Parameter sync (`PARAMS -> FETCH ALL`):** `1,369` ArduCopter V4.7.3 params loaded in `< 4 s`; `get_params` read `0.95 ms`.

## Hard Rules & Real Traps Caught

1. **Install `libopengl0` on minimal Debian/Ubuntu (`libOpenGL.so.0 => not found`):**
   If unpacking or installing on headless/minimal Debian 13 (`trixie`) without desktop GLVND packages, `ldd /usr/bin/freebodyproblem` fails on `libOpenGL.so.0`. Install `libopengl0` via `apt` (or extract `libopengl0` into a sandbox `LD_LIBRARY_PATH`).
2. **Desktop X11/Wayland vs Headless `Xvfb` CPU Load:**
   Under `Xvfb`, Mesa falls back to software `llvmpipe` (`392%–1082%` CPU across threads). Always launch on a real X11/Wayland desktop session for hardware GPU rendering (`VA-API` video decode still binds `Radeon 8060S` in `SETTINGS -> GPU`).
3. **Work Around `upload_mission` `MAV_MISSION_RESULT 255` C++ Race (`mcp_server.cpp:1557–1569`):**
   `upload_mission()` waits on `v->sender().upload_active()` and immediately reads `v->snapshot(snap)`. On fast SITL/UDP links, `upload_active()` clears slightly before the vehicle thread writes `MISSION_ACK` into `snap.state`, causing `upload_mission` to return `isError: true` (`Mission upload FAILED (MAV_MISSION_RESULT 255)`) even when the drone accepted the mission (`[sys1] mission upload accepted`). **Agent rule:** When `upload_mission` returns `255`, verify with `get_mission(vehicle=N, download=true)` or `get_messages(vehicle=N)` before retrying.
4. **Operator Must Click `PARAMS -> FETCH ALL` Before `get_params` / `set_param`:**
   Both tools fail (`"No parameters fetched yet"` / `"Unknown parameter"`) until the human clicks **FETCH ALL** in the `PARAMS` tab and waits `~5 s` for all `1,369` params to finish streaming. Also note ArduCopter `4.7.x` renamed `WPNAV_SPEED` to `WP_SPD` — search with `get_params(prefix=...)` first.
5. **Wait for EKF3 GPS Fusion Before `arm`:**
   Cold `ArduCopter` SITL boots pass `gps.fix_type >= 3` ~2–3 s before `EKF3` finishes fusing GPS. Wait until `get_messages` contains `"EKF3 IMU0 is using GPS"` (~6–8 s) or `arm` fails with `PreArm: Need Position Estimate`.
6. **Multi-Vehicle UDP Multiplexing:**
   Multiple `ArduCopter` vehicles (`--sysid 1`, `--sysid 2`) can target the **single** `udp:0.0.0.0:14550` socket (`--serial0 udpclient:127.0.0.1:14550`). `backend/link/link.cpp` tracks per-vehicle `sockaddr_in` peers automatically.

## Settings & MCP Config (`$XDG_CONFIG_HOME/freebodyproblem/settings.json`)

```json
{
  "active_theme": "Tactical",
  "mcp_enabled": true,
  "mcp_port": 8737,
  "mcp_actions_enabled": true,
  "mcp_token": "replace-with-random-token",
  "mcp_auto_allow": {},
  "mcp_instructions": "Keep altitude under 50 m and obey separation."
}
```

- **Claude Code:** `claude mcp add freebodyproblem -- /usr/bin/freebodyproblem-mcp`
- **Direct HTTP:** `POST http://127.0.0.1:8737/mcp` with `Authorization: Bearer <token>` and stateful `Mcp-Session-Id` header.
- **Safety behavior:** Keep `mcp_auto_allow` empty (`{}`) in production so `arm`, `takeoff`, `goto`, `upload_mission`, `start_mission`, and `set_param` require a human pointer click on `ALLOW` (`Enter` is ignored; `Escape` or `45 s` timeout refuses). `goto` / `takeoff` run 3D path checks against other armed vehicles and display red `SEPARATION` warnings within `10 m` horizontal / `5 m` vertical.

## Dual-ArduCopter SITL Verification Harness

```bash
curl -fsSL -o arducopter https://firmware.ardupilot.org/Copter/stable/SITL_x86_64_linux_gnu/arducopter
chmod +x arducopter
curl -fsSL -o copter.parm https://raw.githubusercontent.com/ArduPilot/ardupilot/master/Tools/autotest/default_params/copter.parm

mkdir -p run0 run1
(cd run0 && ../arducopter -w -I0 --sysid 1 --model + --home 44.4710,26.0770,88,0 --defaults ../copter.parm --serial0 udpclient:127.0.0.1:14550) &
(cd run1 && ../arducopter -w -I1 --sysid 2 --model + --home 44.4714,26.0774,88,180 --defaults ../copter.parm --serial0 udpclient:127.0.0.1:14550) &
freebodyproblem &
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-19-lab-free-body-problem-gcs · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-19-lab-free-body-problem-gcs/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
