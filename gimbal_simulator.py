import numpy as np
import matplotlib.pyplot as plt

# --- 1. Same Day 1 setup & AGV pitch profile ---
rng = np.random.default_rng(42)
dt = 0.01
t = np.arange(0, 25.0, dt)
n = len(t)
g = 9.81

def smooth_ramp(time, t_start, t_end, y_start, y_end):
    u = np.clip((time - t_start) / (t_end - t_start), 0.0, 1.0)
    return y_start + (y_end - y_start) * 0.5 * (1.0 - np.cos(np.pi * u))

pitch_true_deg = np.zeros(n)
for i, ti in enumerate(t):
    if 3.0 <= ti < 5.0:
        pitch_true_deg[i] = smooth_ramp(ti, 3.0, 5.0, 0.0, 15.0)
    elif 5.0 <= ti < 9.0:
        pitch_true_deg[i] = 15.0
    elif 9.0 <= ti < 11.0:
        pitch_true_deg[i] = smooth_ramp(ti, 9.0, 11.0, 15.0, 0.0)
    elif 17.0 <= ti < 19.0:
        pitch_true_deg[i] = smooth_ramp(ti, 17.0, 19.0, 0.0, 35.0)
    elif 19.0 <= ti < 21.0:
        pitch_true_deg[i] = 35.0
    elif 21.0 <= ti < 23.0:
        pitch_true_deg[i] = smooth_ramp(ti, 21.0, 23.0, 35.0, 0.0)

pitch_true = np.deg2rad(pitch_true_deg)
pitch_rate_true = np.gradient(pitch_true, dt)
chassis_ang_acc = np.gradient(pitch_rate_true, dt)

# --- 2. Same Day 1 disturbances, sensors & complementary filter ---
a_lin_x = np.zeros(n)
a_lin_x[(t >= 11.0) & (t < 11.6)] = -2.5

gravel_mask = (t >= 12.5) & (t < 16.5)
ax_gravel = np.zeros(n)
az_gravel = np.zeros(n)
ax_gravel[gravel_mask] = rng.normal(0.0, 2.0, gravel_mask.sum())
az_gravel[gravel_mask] = rng.normal(0.0, 2.0, gravel_mask.sum())

ax_meas = g * np.sin(pitch_true) + a_lin_x + ax_gravel + rng.normal(0.0, 0.15, n)
az_meas = -g * np.cos(pitch_true) + az_gravel + rng.normal(0.0, 0.15, n)
pitch_acc = np.arctan2(ax_meas, -az_meas)

gyro_bias = np.deg2rad(0.6)
gyro_meas = pitch_rate_true + gyro_bias + rng.normal(0.0, np.deg2rad(0.15), n)

alpha = 0.992
pitch_fused = np.zeros(n)
for k in range(1, n):
    gyro_step = pitch_fused[k - 1] + gyro_meas[k] * dt
    pitch_fused[k] = alpha * gyro_step + (1.0 - alpha) * pitch_acc[k]

# --- 3. Gimbal physical parameters & PID gains ---
J = 0.004                  # Moment of inertia (kg*m^2) — ~250 g camera assembly
b = 0.02                   # Viscous damping (N*m*s/rad)
m_cam = 0.25               # Camera mass (kg)
l_cg = 0.004               # 4 mm CG offset from pivot axis (m)
tau_cg_max = m_cam * g * l_cg   # ~0.0098 N*m gravity imbalance torque

tau_max = 0.12             # Motor torque limit (N*m, ~1.2 kg*cm micro gimbal/servo)
limit_rad = np.deg2rad(45.0)    # Mechanical hard stops (+/-45 deg)

# PID controller gains (tuned for ~50 deg phase margin at 100 Hz)
Kp = 0.90                  # Proportional gain (N*m/rad)
Ki = 0.60                  # Integral gain (N*m/(rad*s))
Kd = 0.09                  # Derivative gain (N*m*s/rad)
tau_d = 0.02               # Low-pass filter time constant on derivative term (s)

def simulate_gimbal(target_rad, chassis_acc, pitch_true_rad):
    theta_g = np.zeros(n)
    omega_g = np.zeros(n)
    tau_log = np.zeros(n)
    sat_log = np.zeros(n, dtype=bool)

    integral = 0.0
    d_filt = 0.0
    err_prev = target_rad[0] - theta_g[0]
    d_alpha = tau_d / (tau_d + dt)

    for k in range(1, n):
        # PID control law with filtered derivative
        err = target_rad[k] - theta_g[k - 1]
        d_raw = (err - err_prev) / dt
        d_filt = d_alpha * d_filt + (1.0 - d_alpha) * d_raw

        tau_unsat = Kp * err + Ki * integral + Kd * d_filt
        tau_cmd = np.clip(tau_unsat, -tau_max, tau_max)

        # Conditional anti-windup (pause integral if pushing further into saturation)
        if (tau_unsat == tau_cmd) or (np.sign(err) != np.sign(tau_cmd)):
            integral += err * dt

        # Plant dynamics (semi-implicit Euler)
        theta_cam_prev = pitch_true_rad[k - 1] + theta_g[k - 1]
        tau_grav = -tau_cg_max * np.cos(theta_cam_prev)
        alpha_g = (tau_cmd - b * omega_g[k - 1] + tau_grav) / J - chassis_acc[k]

        omega_g[k] = omega_g[k - 1] + alpha_g * dt
        theta_g[k] = theta_g[k - 1] + omega_g[k] * dt

        # Mechanical hard stops
        if theta_g[k] > limit_rad:
            theta_g[k] = limit_rad
            omega_g[k] = min(omega_g[k], 0.0)
        elif theta_g[k] < -limit_rad:
            theta_g[k] = -limit_rad
            omega_g[k] = max(omega_g[k], 0.0)

        tau_log[k] = tau_cmd
        sat_log[k] = abs(tau_unsat) > tau_max
        err_prev = err

    return theta_g, tau_log, sat_log

# --- 4. Run comparisons ---
theta_g_ideal = -pitch_fused
theta_g_pid_fused, tau_fused, sat_fused = simulate_gimbal(-pitch_fused, chassis_ang_acc, pitch_true)
theta_g_pid_raw, tau_raw, sat_raw = simulate_gimbal(-pitch_acc, chassis_ang_acc, pitch_true)

# Camera world-frame pointing angle (0 deg = perfectly level horizon)
cam_none_deg = pitch_true_deg
cam_ideal_deg = pitch_true_deg + np.rad2deg(theta_g_ideal)
cam_fused_deg = pitch_true_deg + np.rad2deg(theta_g_pid_fused)
cam_raw_deg = pitch_true_deg + np.rad2deg(theta_g_pid_raw)

rmse = lambda err_deg: np.sqrt(np.mean(err_deg ** 2))

print("--- Day 3: Camera Horizon Stabilization Summary ---")
for name, cam in [
    ("No gimbal (rigid mount)", cam_none_deg),
    ("PID + raw accelerometer", cam_raw_deg),
    ("Ideal (-pitch_fused)", cam_ideal_deg),
    ("PID + fused IMU", cam_fused_deg),
]:
    print(f"{name:24s} | RMSE: {rmse(cam):5.2f} deg | Max |err|: {np.max(np.abs(cam)):5.2f} deg")

print(f"\nPeak torque (fused/raw)  : {np.max(np.abs(tau_fused)):.3f} / {np.max(np.abs(tau_raw)):.3f} N*m (limit: +/-{tau_max:.2f} N*m)")
print(f"Saturation % (fused/raw) : {100.0 * sat_fused.mean():.1f}% / {100.0 * sat_raw.mean():.1f}%")

# --- 5. Plot Chassis vs Gimbal, Horizon Error, and Motor Torque ---
fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)

axes[0].plot(t, pitch_true_deg, "k:", linewidth=1.8, label="True AGV Pitch")
axes[0].plot(t, np.rad2deg(theta_g_ideal), color="tab:green", linestyle="--", label="Ideal Gimbal Target (-pitch_fused)")
axes[0].plot(t, np.rad2deg(theta_g_pid_fused), color="tab:blue", linewidth=1.8, label="PID Gimbal Angle (fused IMU)")
axes[0].axhline(45, color="gray", linestyle=":", linewidth=0.9, label="Hard stops (+/-45 deg)")
axes[0].axhline(-45, color="gray", linestyle=":", linewidth=0.9)
axes[0].set_ylabel("Angle (deg)")
axes[0].set_title("Day 3: Dynamic Camera Gimbal Stabilization (Inertia, Damping & PID)")

axes[1].plot(t, cam_raw_deg, color="tab:orange", alpha=0.45, label="Camera Error: PID + Raw Accel")
axes[1].plot(t, cam_ideal_deg, color="tab:green", linestyle="--", linewidth=1.5, label="Camera Error: Ideal (-pitch_fused)")
axes[1].plot(t, cam_fused_deg, color="tab:blue", linewidth=1.8, label="Camera Error: PID + Fused IMU")
axes[1].axhline(0, color="k", linestyle=":", linewidth=1.2, label="Level horizon (0 deg)")
axes[1].set_ylabel("Horizon Error (deg)")

axes[2].plot(t, tau_raw, color="tab:orange", alpha=0.4, label="Motor Torque: Raw Accel")
axes[2].plot(t, tau_fused, color="tab:blue", linewidth=1.8, label="Motor Torque: Fused IMU")
axes[2].axhline(tau_max, color="crimson", linestyle="-.", linewidth=1.0, label="Torque limit (+/-0.12 N*m)")
axes[2].axhline(-tau_max, color="crimson", linestyle="-.", linewidth=1.0)
axes[2].set_ylabel("Torque (N*m)")
axes[2].set_xlabel("Time (s)")

for idx, ax in enumerate(axes):
    ax.axvspan(11.0, 11.6, color="gold", alpha=0.16, label="Hard brake" if idx == 1 else None)
    ax.axvspan(12.5, 16.5, color="brown", alpha=0.10, label="Gravel patch" if idx == 1 else None)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left" if idx > 0 else "lower left", fontsize=7.5, ncol=2)

plt.tight_layout()
plt.show()