---
name: mav-agent-ap-mcp
description: "Lab-verified ArduPilot MCP flight control, safety guardrails, schema traps, and OpenCV CSRT visual-servoing playbook for rmackay9/AP_MCP v0.1.0-beta1 (GPL-3.0) and snktshrma/mav_agent v0.1.0 (MIT)."
metadata:
  author: robotikamagazine
  issue: "047"
  license: "GPL-3.0-or-later (AP_MCP) + MIT (mav_agent)"
  repos: "https://github.com/rmackay9/AP_MCP | https://github.com/snktshrma/mav_agent"
  verified_version: "ap_mcp v0.1.0-beta1 (commit 7c2e2b8) & mav_agent v0.1.0"
  verified_bench: "AMD Strix Halo (128 GB, Debian 13 trixie, ArduCopter V4.7.3 SITL, local llama-server qwen3.8-flash-next)"
  score: "7.8/10 (AP_MCP 9.0/10, mav_agent 5.5/10)"
---

# AP_MCP & mav_agent — Verified ArduPilot MCP & Visual-Servoing Playbook

Head-to-head lab benchmark on **AMD Strix Halo** (`Debian 13`, `ArduCopter V4.7.3 SITL`) comparing **`rmackay9/AP_MCP` `v0.1.0-beta1`** (`GPL-3.0`, Rust 1.88 single binary, `11.1 MB`, `33` tools / `13` readonly) against **`snktshrma/mav_agent` `v0.1.0`** (`MIT`, Python FastAPI + LangGraph + OpenCV CSRT, `23` tools).

## Verified Bench Telemetry (2026-12-19, ArduCopter V4.7.3 SITL)

| Metric | `AP_MCP v0.1.0-beta1` (Rust stdio) | `mav_agent v0.1.0` (Python HTTP `:8765`) | `#045 Free Body Problem` (`v0.9.5` C++20) |
| --- | --- | --- | --- |
| **Cold Boot / Init** | **`4.13 ms`** | `773.02 ms` (`187×` slower) | `2.66 ms` stdio bridge |
| **100-Call State Read (`p50`)** | **`0.049 ms`** (`0.037–0.424 ms`) | `66.391 ms` (`60.56–1,921.1 ms`) | `0.150 ms` (`0.10–1.23 ms`) |
| **Resident Memory (`VmRSS`)** | **`9,308 KB` (`9.1 MB`)** bare / `27,340 KB` (`26.7 MB`) w/ `apm.pdef.json` | `124,464 KB` (`121.5 MB`) | `281 MB` (2 SITLs + 3D SRTM) |
| **Flight Tools / Readonly** | `33` flight / `13` `--profile readonly` | `23` tools (no readonly profile) | `20` tools (human `ALLOW` modal) |
| **Safety Caps** | Hard CLI flags + `apm.pdef.json` ranges | **None** | Human `ALLOW` + `10m H / 5m V` sep |
| **Visual Tracking** | None | **OpenCV CSRT `7.71 ms/f` (`90/90`, `0.928` IoU)** | Camera view placeholder |

## Recommended Production Architecture (Best of Both)

1. **Use `rmackay9/AP_MCP` for ALL flight, mission, and parameter control (`GPL-3.0` standalone process):**
   Always start `ap_mcp` with explicit operational bounds and companion identity (`SYSID 250`, leaving `SYSID 255` for your GCS):
   ```bash
   ./ap_mcp \
     --connection tcpout:127.0.0.1:5762 \
     --max-altitude-m 15 \
     --max-distance-m 30 \
     --max-speed-m-s 4 \
     --autonomous-modes-only \
     --protect-parameters \
     --simulators-only
   ```
   - Verified refusals (`0.097–0.184 ms`): `arm_and_takeoff(25)` refused (`>15 m`), `move_relative(45)` refused (`>30 m`), `set_mission(501 m WP)` refused pre-upload (`>30 m`), `set_speed(8)` refused (`>4 m/s`), `set_mode("STABILIZE")` refused (`--autonomous-modes-only`), `set_parameter("ARMING_CHECK", 0)` refused (`--protect-parameters`), and `set_parameter("WP_SPD", -2)` / `9999` refused (`0.1–20` `apm.pdef.json` range).
2. **Keep `AP_MCP` (`GPL-3.0`) process-isolated:** Never statically link `ap_mcp_core`/`ap_mcp_mavlink` crates into proprietary closed-source binaries; invoke `ap_mcp` as an external stdio MCP server.
3. **Use `snktshrma/mav_agent` (`MIT`) ONLY for its `DroneVisualServoingController` + `TrackerCSRT` loop (`7.71 ms/frame` CPU):** Feed RTSP (`--image-source rtsp`) or direct frames rather than default UDP.

## Hard Traps & Real Bugs Caught on Halo

1. **`AP_MCP` `BATT_CAPACITY = -5` Range Blind Spot:**
   `set_parameter("WP_SPD", -2)` was refused (`0.1 to 20`), but `set_parameter("BATT_CAPACITY", -5)` **succeeded** (`"documented": true`) because ArduPilot's upstream `apm.pdef.json` omits a `<Range>` tag on `BATT_CAPACITY`. **Agent rule:** Never rely solely on `apm.pdef.json` for electrical/capacity bounds — validate positive battery/current values in your client.
2. **`AP_MCP` `set_mission` Requires `RETURN_TO_LAUNCH`, Not `RTL`:**
   Passing `{"command": "RTL"}` returns `invalid arguments for 'set_mission': item N: 'RTL' is not a command name or MAV_CMD number`. Use `RETURN_TO_LAUNCH` (or `MAV_CMD` `20`), `TAKEOFF`, `WAYPOINT`, `LOITER_UNLIM`, `LOITER_TURNS`, `LOITER_TIME`, `LAND`.
3. **`AP_MCP` `set_yaw` / `wait_until` Exact Schema Fields:**
   `set_yaw` takes `yaw_deg` (not `angle_deg`) + optional `relative`; `wait_until` takes typed booleans/numbers (`{"armed": false, "timeout_s": 40}`) rather than `{"condition": "disarmed"}`; `set_mission` items take `lat_deg` / `lon_deg` (not `lat` / `lon`).
4. **`mav_agent` Strict-String Required Tool Schemas (`skills/registry.py:55`):**
   Every tool parameter is generated as required `str`. Calling `vehicle_state` with `{}` fails with `-32602 Invalid tool arguments: Field required ('timeout', 'rate_hz')`, and `arm_takeoff` with `{"altitude": 10}` fails with `Input should be a valid string`. **Fix:** Pass strings (`{"altitude": "10", "timeout": "2", "rate_hz": "5"}`) or patch `skills/registry.py` to use `Optional[str | float]`.
5. **`mav_agent` `defaults.py:13` Hardcoded Tailscale IP & Missing `gst-launch-1.0`:**
   `QWEN_DEFAULT_BASE_URL` defaults to a hardcoded private `100.x` Tailscale IP rather than `127.0.0.1:8000/v1`, and default `--image-source udp` fails immediately with `FileNotFoundError: 'gst-launch-1.0'` on minimal Linux lacking GStreamer CLI tools. Always pass `--qwen-base-url` explicitly and use `--image-source rtsp` (OpenCV `VideoCapture`) or install `gstreamer1.0-tools` + `gstreamer1.0-plugins-bad`/`libav`.
6. **`mav_agent` `move_to_position` One-Shot Packet & `60 s` Blind Takeoff Hang:**
   `move_to_position` fires one `SET_POSITION_TARGET_LOCAL_NED` packet and returns `"Position target sent once"` in `0.59 ms` without waiting for arrival (`x=0.01 m` `4 s` later). `get_param("BATT_CAPACITY")` failed (`Could not read parameter BATT_CAPACITY.`), and during a LangGraph run with local `qwen3.8-flash-next`, `arm` returned success before `takeoff` auto-disarmed, causing `_wait_takeoff_altitude` to spin blindly for the full `60.0 s` (`TAKEOFF_ALT_WAIT_TIMEOUT_S`) before failing.
7. **Public `mav_agent` Repo Delta vs. Blog Post:**
   The public `main` branch of `snktshrma/mav_agent` contains `23` single-vehicle skills; `ros2_backend.py` is explicitly marked `"Only Stub, yet to be completed"`, and the blog's `20`-drone swarm formation and `SQLite + OpenCLIP` spatio-temporal memory are not present in the public repo.

## Verified SITL + Dual-MCP Harness

```bash
# 1. Fetch official ArduCopter SITL + AP_MCP v0.1.0-beta1 Linux binary
curl -fsSL -o ap_mcp https://github.com/rmackay9/AP_MCP/releases/download/v0.1.0-beta1/ap_mcp-linux-ap_mcp
chmod +x ap_mcp
curl -fsSL -o arducopter https://firmware.ardupilot.org/Copter/stable/SITL_x86_64_linux_gnu/arducopter
chmod +x arducopter
curl -fsSL -o copter.parm https://raw.githubusercontent.com/ArduPilot/ardupilot/master/Tools/autotest/default_params/copter.parm

# 2. Boot SITL exposing serial0 on TCP 5860 + serial1 on TCP 5862
./arducopter --wipe --model quad --home 44.4710,26.0770,80,0 --speedup 3 --sysid 1 \
  --instance 10 --serial0 tcp:5860 --serial1 tcp:5862 --serial2 none --defaults copter.parm &

# 3. Run AP_MCP with strict safety fences
./ap_mcp --connection tcpout:127.0.0.1:5860 --max-altitude-m 15 --max-distance-m 30 \
  --max-speed-m-s 4 --autonomous-modes-only --protect-parameters --simulators-only
```

---
*Visual proof, X-Ray plates & full report: https://robotikamagazine.com/issues/2026-12-19-lab-mav-agent-ap-mcp · Raw SKILL.md: https://robotikamagazine.com/issues/2026-12-19-lab-mav-agent-ap-mcp/skill.md · [Robotika Magazine](https://robotikamagazine.com)*
