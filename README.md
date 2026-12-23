# AGV IMU Sensor Fusion and Gimbal Stabilization

A three-stage, 100 Hz Python simulation for inertial attitude estimation, tilt safety cutoff checking, and active PID camera gimbal stabilization on an automated ground vehicle (AGV).

- **Author:** Almubarak Yusuff (`the-enlightened-hermit`)
- **Track:** Acc²n_AGV_01a — Aerospace Engineering
- **Date:** December 23, 2026
- **Stack:** Python 3, NumPy, Matplotlib (`np.random.default_rng(42)` for reproducible runs)

---

## Project Overview

1. **Day 1 — 1-Axis Pitch Fusion (`IMU_simulator.py`):** Fuses noisy 100 Hz accelerometer readings and a biased gyroscope using a complementary filter (`α = 0.992`) through smooth pitch ramps, a `-2.5 m/s²` hard brake, and a gravel patch.
2. **Day 2 — 3-Axis Attitude & Tilt Safety Cutoff (`IMU_simulator_day_2.py`):** Extends the filter to roll, pitch, and tilt-compensated yaw using a 3-axis accelerometer, gyroscope, and magnetometer, and audits false alarms versus real triggers at a `30°` tilt safety cutoff.
3. **Day 3 — Dynamic Camera Gimbal Stabilization (`gimbal_simulator.py`):** Models a 1-axis mast-mounted camera gimbal with inertia, viscous damping, gravity imbalance torque, torque saturation, and `±45°` hard stops, comparing raw-accelerometer PID control against fused-IMU PID control.

---

## Key Simulation Parameters

| Category | Parameter | Value |
| :--- | :--- | :--- |
| Timing | Duration / timestep / samples | `25.0 s` / `Δt = 0.01 s` (`100 Hz`) / `2,500` |
| Disturbances | Hard brake (`11.0–11.6 s`) / Gravel (`12.5–16.5 s`) | `-2.5 m/s²` (X) / `σ = 2.0 m/s²` per axis |
| Accelerometer | White noise (per axis) | `σ = 0.15 m/s²` |
| Gyroscope | White noise / Constant bias (roll, pitch, yaw) | `σ = 0.15°/s` / `0.4°/s`, `0.6°/s`, `-0.5°/s` |
| Magnetometer (Day 2) | Field (`B_N`, `B_D`) / White noise | `25.0 μT`, `38.0 μT` / `σ = 0.6 μT` per axis |
| Complementary filter | Roll & pitch `α` / Yaw `α_yaw` | `0.992` (`τ = 1.24 s`) / `0.98` (`τ = 0.49 s`) |
| Gimbal plant (Day 3) | `J` / `b` / `m_cam` / `l_cg` | `0.004 kg·m²` / `0.02 N·m·s/rad` / `0.25 kg` / `0.004 m` |
| Actuator & PID | Torque limit / Hard stops / `Kp, Ki, Kd` / `τ_d` | `±0.12 N·m` / `±45°` / `0.90, 0.60, 0.09` / `0.02 s` |

---

## Results Summary

### Day 1 — 1-Axis Pitch Estimation (`IMU_simulator.py`)

| Estimator | Pitch RMSE |
| :--- | :--- |
| Accelerometer only | `5.13°` |
| Gyroscope only | `8.69°` |
| Complementary filter (`α = 0.992`) | `1.06°` |

The complementary filter lowers pitch RMSE by **79.3%** versus the accelerometer only and **87.8%** versus the unaided gyroscope.

### Day 2 — 3-Axis Attitude & 30° Safety Cutoff (`IMU_simulator_day_2.py`)

| Axis | Accel / Raw Mag RMSE | Tilt-Comp Mag RMSE | Gyro-Only RMSE | Fused RMSE |
| :--- | :--- | :--- | :--- | :--- |
| Roll | `4.86°` | — | `5.70°` | `0.60°` |
| Pitch | `5.11°` | — | `8.60°` | `0.97°` |
| Yaw | `22.35°` | `1.86°` | `6.08°` | `1.17°` |

**30° Tilt Safety Cutoff Audit:**
- Accelerometer-only false alarms (`t < 17.0 s`): **10** (first at `12.96 s`)
- Fused false alarms (`t < 17.0 s`): **0** (`None`)
- First real hill trigger (`t ≥ 17.0 s`): **`18.51 s`** (true pitch) vs. **`18.47 s`** (fused — `0.04 s` early)

### Day 3 — Dynamic Camera Gimbal Stabilization (`gimbal_simulator.py`)

| Configuration | Horizon RMSE | Max \|Error\| | Peak Torque | Saturation |
| :--- | :--- | :--- | :--- | :--- |
| No gimbal (rigid mount) | `14.87°` | `35.00°` | — | — |
| PID + raw accelerometer | `3.65°` | `16.19°` | `0.120 N·m` | `21.8%` |
| Ideal (`-pitch_fused`) | `1.06°` | `4.90°` | — | — |
| PID + fused IMU | `1.11°` | `5.11°` | `0.036 N·m` | `0.0%` |

Fused-IMU PID control reduces horizon RMSE by **92.5%** versus a rigid mount and **69.6%** versus raw-accelerometer PID, while keeping peak torque at `30.0%` of the `±0.12 N·m` limit with `0.0%` saturation in this simulated run.

![Day 3 Dynamic Camera Gimbal Stabilization](gimbal_stabilisation.png)

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `IMU_simulator.py` | Day 1: 100 Hz 1-axis pitch complementary filter and disturbance benchmark |
| `IMU_simulator_day_2.py` | Day 2: 3-axis roll, pitch, tilt-compensated yaw, and 30° cutoff audit |
| `gimbal_simulator.py` | Day 3: Dynamic 1-axis PID gimbal stabilization with anti-windup and torque limits |
| `gimbal_stabilisation.png` | Day 3 Matplotlib output plot |
| `AGV pitch Estimation diagram` | Day 1 Matplotlib output plot |
| `3-AGV.png` | Day 2 Matplotlib output plot |

---

## How to Run

Run in any terminal (Command Prompt, PowerShell, Git Bash, or VS Code terminal) with Python 3 installed:

```bash
git clone [https://github.com/the-enlightened-hermit/agv-imu-gimbal-simulation.git](https://github.com/the-enlightened-hermit/agv-imu-gimbal-simulation.git)
cd agv-imu-gimbal-simulation
pip install numpy matplotlib
python IMU_simulator.py
python IMU_simulator_day_2.py
python gimbal_simulator.py
```

*Note: On macOS/Linux, use `pip3` and `python3`. On Windows, if `python` is not on `PATH`, use `py` and `py -m pip install numpy matplotlib`.*

---

## Limitations & Next Steps

- **Decoupled Day 3 input and cutoff logic:** `gimbal_simulator.py` uses the Day 1 1-axis pitch filter rather than Day 2's `pitch_fused`, and continues tracking through the `35°` climb without engaging a `30°` hold/cutoff latch.
- **Euler-angle singularity:** Day 2's Euler-rate mapping uses `tan(θ)` and divides by `cos(θ)`, breaking down near `±90°` pitch. Migrating to a quaternion complementary filter or Extended Kalman Filter (EKF) avoids gimbal lock and enables adaptive accelerometer weighting during shocks.
- **Simplified sensor and actuator models:** Gyroscope biases are constant (no thermal drift or random walk), magnetometer errors omit hard-/soft-iron distortion, and the gimbal omits backlash, electrical lag, and multi-axis coupling.
- **Hardware validation:** Port the estimator and PID loop to a microcontroller/IMU bench rig (e.g., Arduino with an MPU-6050 class sensor) to test real vibration response and settling time.
