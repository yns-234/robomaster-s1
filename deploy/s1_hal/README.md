# s1_hal — RoboMaster S1 hardware abstraction layer

One control contract, three backends, so a policy or teleop loop written against the HAL can
run in simulation today and move to real hardware later **without rewriting the loop**.

> **Honest status.** The RoboMaster **S1 has no publicly released external SDK**. `SimHAL` and
> `MockRealHAL` run today. `RealHAL` is a **skeleton**: its safety layer is implemented, but its
> serial/network transports are gated placeholders that raise `NotImplementedError`. Nothing in
> this package can drive a real S1 yet. See `docs/04_*.md` (the Chinese real-robot bring-up and
> SDK plan) for the route comparison, the real-spec table, and the step-by-step bring-up /
> fallback plan.

This package is **additive**: it does not modify the shared core
(`tasks/robomaster/common/mecanum_physics.py`, `deploy/robomaster/runtime/*`). It wraps them.

## Layout

| file | role |
|---|---|
| `types.py` | canonical units, coordinate frames, rates, limits, command/state dataclasses |
| `params.py` | real-spec parameter table with provenance (official / CAD-sim / estimated) + defaults |
| `base.py` | abstract interfaces `Motor / Gimbal / Camera / IMU / Chassis / S1HAL` |
| `safety.py` | `SafetyLayer`: default-disarmed, ARM, heartbeat watchdog, latched e-stop, clamps |
| `sim_hal.py` | `SimHAL` — wraps the real-physics MuJoCo lane (**implemented**) |
| `mock_real_hal.py` | `MockRealHAL` — hardware-free loopback / replay (**implemented as a mock**) |
| `real_hal.py` | `RealHAL` — real-hardware **skeleton** (safety real, bus placeholder) |
| `selftest.py` | closed-loop self-test → `train_runs/hal_selftest.json` |

## The contract

### Units & coordinate frames (canonical)

- **Chassis** (body frame): `vx` forward **+** (m/s), `vy` left **+** (m/s), `wz` CCW **+** (rad/s).
- **Gimbal**: `yaw` CCW **+** (rad); `pitch` **DOWN-positive** (rad) — the sim/policy convention.
  DJI hardware reports pitch **UP-positive**; `RealHAL` applies a calibrated sign
  (`SignCalibration.gimbal_pitch`, default `-1`) to bridge the two. **Never assume the sign —
  measure it on a suspended stand.**
- **IMU**: body-frame gyro (rad/s) and accel (m/s²); attitude `(roll, pitch, yaw)` world z-up (rad).
- **Camera**: RGB `uint8 (H, W, 3)`.
- **Wheels**: `(fl, fr, rl, rr)` rad/s.

### Rates & limits

- Control tick `CONTROL_DT = 0.05 s` → `CONTROL_HZ = 20 Hz` (matches the sim lane and EP push freq).
- Sim envelope: `vx ∈ [-0.36, 0.50]`, `|vy| ≤ 0.40` m/s, `|wz| ≤ 1.50` rad/s;
  gimbal `|yaw| ≤ 250°`, `pitch ∈ [-20°, +35°]` (down+), max step `27°/tick`, max rate `540°/s`.
- First-upload real limits are deliberately tighter (`vx ≤ 0.20`, `vy ≤ 0.15`, `wz ≤ 0.60`,
  gimbal rate `180°/s`) — see `default_chassis_limits("first")` / `default_gimbal_limits("real")`.

### Interfaces (signatures)

```python
class Motor:
    def set_wheel_speeds(self, speeds_rad_s: Sequence[float]) -> None: ...
    def read_wheel_speeds(self) -> tuple[float, float, float, float]: ...
    @property
    def limits(self) -> MotorLimits: ...

class Gimbal:
    def move_to(self, yaw_rad: float, pitch_rad: float) -> None: ...
    def drive_rate(self, yaw_rate_rad_s: float, pitch_rate_rad_s: float) -> None: ...
    def read_angles(self) -> tuple[float, float]: ...
    def read_rates(self) -> tuple[float, float]: ...
    def stop(self) -> None: ...
    @property
    def limits(self) -> GimbalLimits: ...

class Camera:
    def start_stream(self) -> None: ...
    def stop_stream(self) -> None: ...
    def read_rgb(self) -> np.ndarray: ...        # uint8 (H, W, 3)
    @property
    def spec(self) -> CameraSpec: ...

class IMU:
    def read_gyro(self) -> tuple[float, float, float]: ...
    def read_accel(self) -> tuple[float, float, float]: ...
    def read_attitude(self) -> tuple[float, float, float]: ...
    @property
    def spec(self) -> IMUSpec: ...

class Chassis:
    def drive_velocity(self, vx: float, vy: float, wz: float) -> None: ...
    def read_velocity(self) -> tuple[float, float, float]: ...
    def read_pose(self) -> tuple[float, float, float]: ...   # x, y, yaw
    def stop(self) -> None: ...
    @property
    def limits(self) -> ChassisLimits: ...

class S1HAL:
    motor: Motor; gimbal: Gimbal; camera: Camera; imu: IMU; chassis: Chassis
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def step(self, cmd: HALCommand | None = None) -> HALState: ...
    def read_state(self) -> HALState: ...
    def arm(self) -> tuple[bool, str]: ...
    def disarm(self, reason: str = "disarmed") -> None: ...
    def estop(self, reason: str = "operator_estop") -> None: ...
    def clear_estop(self) -> tuple[bool, str]: ...
    def safety_status(self) -> SafetyStatus: ...
    @property
    def capabilities(self) -> Capabilities: ...
    @property
    def control_hz(self) -> float: ...
```

## Backends

- **`SimHAL(scene_id=1, seed=0, render_camera=True, ...)`** — drives the genuine 6-DoF S1 v5
  MuJoCo lane (`tools/robomaster/world_track_phys/phys_rl_env.py`). `step()` reconstructs the
  lane's 5-dim normalized action by inverting its `_scale_action`, so callers speak physical
  units. Reads true physics state (pose, twist, gimbal, gyro/accel, wheels, RGB).
- **`MockRealHAL(mode="loopback"|"replay", ...)`** — no robot, no MuJoCo. Loopback integrates a
  small kinematic/servo model and feeds telemetry back (with injectable latency/staleness);
  replay plays recorded `HALState` frames. Use it to test a policy loop and the safety layer.
- **`RealHAL(config=RealConfig(...))`** — skeleton. `connect()` is refused unless
  `allow_real_hardware=True` **and** `sign.verified_on_stand=True`; even then the placeholder
  transport raises. `EpSdkReference` records the documented EP SDK call shapes for a future
  EP integration; `ep_chassis_speed()` / `ep_gimbal_moveto()` format EP plaintext commands
  (reference only, not sent).

## Safety semantics (all backends)

1. A fresh HAL is **disarmed**; motion requires an explicit `arm()`.
2. `arm()` is refused while e-stop is latched.
3. `estop()` **latches**: outputs zero chassis + hold gimbal; commands refused.
4. `clear_estop()` clears the latch but **stays disarmed** → a re-`arm()` is mandatory.
5. Heartbeat watchdog: consecutive `step()` farther apart than `heartbeat_timeout_s` (0.25 s)
   latches e-stop (`loop_stalled`). A stalled control loop must not keep driving.
6. Stale/invalid telemetry (age > `telemetry_timeout_s`, 0.50 s) latches e-stop where telemetry
   is required. Non-finite command values latch e-stop.
7. Commands are clamped to limits; gimbal absolute targets are slew-rate limited per tick.
8. **There is no fire/blaster command anywhere in this package.**

## Quickstart

```python
from deploy.s1_hal import make_hal, HALCommand, ChassisCommand, GimbalCommand

hal = make_hal("sim", scene_id=1, render_camera=True)   # or "mock" / "real"
hal.connect()
hal.arm()
for _ in range(40):
    hal.step(HALCommand(chassis=ChassisCommand(vx=0.2, vy=0.0, wz=0.1),
                        gimbal=GimbalCommand(yaw_rad=0.2, pitch_rad=0.05)))
st = hal.read_state()
print(st.x_m, st.y_m, st.gimbal_yaw_rad)
hal.estop("done")
hal.disconnect()
```

## Self-test

```bat
set PYTHONDONTWRITEBYTECODE=1
.venv-sim\Scripts\python.exe deploy\s1_hal\selftest.py
```

Writes `train_runs/hal_selftest.json`. Current result: **17 passed, 0 failed, 0 skipped**
(mock loopback + safety watchdogs + SimHAL step/read/e-stop + RealHAL gating). A SimHAL that
cannot build (e.g. missing MuJoCo) is recorded as *skipped*, never silently passed.

## Real-spec provenance

`params.py::real_param_table()` lists every real-robot value with a provenance tag:
`official` (DJI spec / SDK docs), `cad_sim` (from the CAD-derived sim geometry), or `estimated`.
Key official sources: DJI RoboMaster EP specs (`dji.com/cn/robomaster-ep/specs`), the RoboMaster
Developer Guide (`robomaster-dev.readthedocs.io`), and `dji-sdk/RoboMaster-SDK`. **S1-specific
values that DJI does not publish are marked `estimated`, not invented as official.**

## Sim-to-real path

Export a trained policy → run it against `SimHAL` (verify) → `MockRealHAL` (verify the loop and
safety with no hardware) → choose a real route and implement the `RealHAL` transport → stand
test → suspended test → low-speed ground test. The full Chinese walkthrough, safety checklist,
SDK route comparison and fallback plan are in `train_runs/docs/04_*.md` (the Chinese real-robot
bring-up and SDK plan).
