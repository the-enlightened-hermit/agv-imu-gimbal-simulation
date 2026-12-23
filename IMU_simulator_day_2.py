import numpy as np
import matplotlib.pyplot as plt

# Keeps angles inside [-pi, pi] so heading does not jump across +/-180 deg
def wrap_pi(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

rng = np.random.default_rng(42)
dt = 0.01
t = np.arange(0, 25.0, dt)
n = len(t)
g = 9.81

def smooth_ramp(time, t_start, t_end, y_start, y_end):
    u = np.clip((time - t_start) / (t_end - t_start), 0.0, 1.0)
    return y_start + (y_end - y_start) * 0.5 * (1.0 - np.cos(np.pi * u))

# --- 1. True pitch, roll, and yaw profiles ---
pitch_true_deg = np.zeros(n)
roll_true_deg = np.zeros(n)
yaw_true_deg = np.zeros(n)

for i, ti in enumerate(t):
    # Pitch (same as your Day 1 script)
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

    # Roll (NEW: side slope during 15 deg hill, opposite lean on 35 deg hill)
    if 5.5 <= ti < 7.0:
        roll_true_deg[i] = smooth_ramp(ti, 5.5, 7.0, 0.0, 12.0)
    elif 7.0 <= ti < 9.0:
        roll_true_deg[i] = 12.0
    elif 9.0 <= ti < 10.5:
        roll_true_deg[i] = smooth_ramp(ti, 9.0, 10.5, 12.0, 0.0)
    elif 17.5 <= ti < 19.0:
        roll_true_deg[i] = smooth_ramp(ti, 17.5, 19.0, 0.0, -10.0)
    elif 19.0 <= ti < 21.0:
        roll_true_deg[i] = -10.0
    elif 21.0 <= ti < 22.5:
        roll_true_deg[i] = smooth_ramp(ti, 21.0, 22.5, -10.0, 0.0)

    # Yaw / heading (NEW: turn 0 -> 60 deg, hold through hills, turn to 30 deg)
    if 1.0 <= ti < 3.0:
        yaw_true_deg[i] = smooth_ramp(ti, 1.0, 3.0, 0.0, 60.0)
    elif 3.0 <= ti < 23.0:
        yaw_true_deg[i] = 60.0
    elif 23.0 <= ti < 24.5:
        yaw_true_deg[i] = smooth_ramp(ti, 23.0, 24.5, 60.0, 30.0)
    elif ti >= 24.5:
        yaw_true_deg[i] = 30.0

pitch_true = np.deg2rad(pitch_true_deg)
roll_true = np.deg2rad(roll_true_deg)
yaw_true = np.deg2rad(yaw_true_deg)

pitch_rate_true = np.gradient(pitch_true, dt)
roll_rate_true = np.gradient(roll_true, dt)
yaw_rate_true = np.gradient(yaw_true, dt)

# True 3-axis gyroscope body rates (p, q, r)
p_true = roll_rate_true - yaw_rate_true * np.sin(pitch_true)
q_true = pitch_rate_true * np.cos(roll_true) + yaw_rate_true * np.sin(roll_true) * np.cos(pitch_true)
r_true = -pitch_rate_true * np.sin(roll_true) + yaw_rate_true * np.cos(roll_true) * np.cos(pitch_true)

# --- 2. Disturbances (same brake & gravel, now shaking Y sideways too) ---
a_lin_x = np.zeros(n)
a_lin_x[(t >= 11.0) & (t < 11.6)] = -2.5        # m/s^2 backward accel

gravel_mask = (t >= 12.5) & (t < 16.5)
ax_gravel = np.zeros(n)
ay_gravel = np.zeros(n)
az_gravel = np.zeros(n)
ax_gravel[gravel_mask] = rng.normal(0.0, 2.0, gravel_mask.sum())
ay_gravel[gravel_mask] = rng.normal(0.0, 2.0, gravel_mask.sum())
az_gravel[gravel_mask] = rng.normal(0.0, 2.0, gravel_mask.sum())

# --- 3. 3-axis Accelerometer (keeps your Day 1 sign convention: level az = -g) ---
ax_meas = g * np.sin(pitch_true) + a_lin_x + ax_gravel + rng.normal(0.0, 0.15, n)
ay_meas = -g * np.sin(roll_true) * np.cos(pitch_true) + ay_gravel + rng.normal(0.0, 0.15, n)
az_meas = -g * np.cos(roll_true) * np.cos(pitch_true) + az_gravel + rng.normal(0.0, 0.15, n)

roll_acc = np.arctan2(-ay_meas, -az_meas)
pitch_acc = np.arctan2(ax_meas, np.sqrt(ay_meas**2 + az_meas**2))

# --- 4. 3-axis Gyroscope (steady bias drift on every axis) ---
gyro_bias_x = np.deg2rad(0.4)
gyro_bias_y = np.deg2rad(0.6)   # same pitch bias as Day 1
gyro_bias_z = np.deg2rad(-0.5)

gx = p_true + gyro_bias_x + rng.normal(0.0, np.deg2rad(0.15), n)
gy = q_true + gyro_bias_y + rng.normal(0.0, np.deg2rad(0.15), n)
gz = r_true + gyro_bias_z + rng.normal(0.0, np.deg2rad(0.15), n)

# --- 5. Magnetometer (NEW: Earth magnetic field rotated into AGV body frame) ---
B_N = 25.0   # microTesla horizontal North component
B_D = 38.0   # microTesla downward vertical component (dip ~57 deg)

bx1 = B_N * np.cos(yaw_true)
by1 = -B_N * np.sin(yaw_true)
bz1 = np.full(n, B_D)

bx2 = bx1 * np.cos(pitch_true) - bz1 * np.sin(pitch_true)
by2 = by1
bz2 = bx1 * np.sin(pitch_true) + bz1 * np.cos(pitch_true)

mag_noise = 0.6  # microTesla
bx_meas = bx2 + rng.normal(0.0, mag_noise, n)
by_meas = by2 * np.cos(roll_true) + bz2 * np.sin(roll_true) + rng.normal(0.0, mag_noise, n)
bz_meas = -by2 * np.sin(roll_true) + bz2 * np.cos(roll_true) + rng.normal(0.0, mag_noise, n)

# Raw heading WITHOUT tilt compensation (will swing off course on hills/slopes)
yaw_mag_raw = np.arctan2(-by_meas, bx_meas)

# --- 6. Complementary Filters (roll, pitch, and tilt-compensated yaw) ---
alpha = 0.992       # Try changing this to 0.95, 0.98, or 0.995!
alpha_yaw = 0.98

roll_gyro_only = np.zeros(n)
pitch_gyro_only = np.zeros(n)
yaw_gyro_only = np.zeros(n)

roll_fused = np.zeros(n)
pitch_fused = np.zeros(n)
yaw_fused = np.zeros(n)
yaw_mag_comp = np.zeros(n)

yaw_mag_comp[0] = np.arctan2(
    bz_meas[0] * np.sin(roll_fused[0]) - by_meas[0] * np.cos(roll_fused[0]),
    bx_meas[0] * np.cos(pitch_fused[0])
    + by_meas[0] * np.sin(roll_fused[0]) * np.sin(pitch_fused[0])
    + bz_meas[0] * np.cos(roll_fused[0]) * np.sin(pitch_fused[0]),
)

for k in range(1, n):
    # Raw gyro integration (drifts over time)
    roll_gyro_only[k] = roll_gyro_only[k - 1] + gx[k] * dt
    pitch_gyro_only[k] = pitch_gyro_only[k - 1] + gy[k] * dt
    yaw_gyro_only[k] = yaw_gyro_only[k - 1] + gz[k] * dt

    # Convert body gyro rates to Euler rates using previous fused roll & pitch
    phi_p, th_p = roll_fused[k - 1], pitch_fused[k - 1]
    sp, cp = np.sin(phi_p), np.cos(phi_p)
    ct = np.cos(th_p)
    tt = np.tan(th_p)

    phi_dot = gx[k] + (gy[k] * sp + gz[k] * cp) * tt
    th_dot = gy[k] * cp - gz[k] * sp
    psi_dot = (gy[k] * sp + gz[k] * cp) / ct

    # Complementary filter for roll & pitch
    roll_fused[k] = alpha * (roll_fused[k - 1] + phi_dot * dt) + (1.0 - alpha) * roll_acc[k]
    pitch_fused[k] = alpha * (pitch_fused[k - 1] + th_dot * dt) + (1.0 - alpha) * pitch_acc[k]

    # Tilt-compensate magnetometer using the fused roll & pitch
    sr, cr = np.sin(roll_fused[k]), np.cos(roll_fused[k])
    st, ct_now = np.sin(pitch_fused[k]), np.cos(pitch_fused[k])

    b_y_level = bz_meas[k] * sr - by_meas[k] * cr
    b_x_level = bx_meas[k] * ct_now + by_meas[k] * sr * st + bz_meas[k] * cr * st
    yaw_mag_comp[k] = np.arctan2(b_y_level, b_x_level)

    # Complementary filter for yaw (wrapped across +/-180 deg)
    yaw_pred = wrap_pi(yaw_fused[k - 1] + psi_dot * dt)
    yaw_err = wrap_pi(yaw_mag_comp[k] - yaw_pred)
    yaw_fused[k] = wrap_pi(yaw_pred + (1.0 - alpha_yaw) * yaw_err)

# --- 7. Convert to degrees, RMSE, and 30 deg safety cutoff check ---
roll_acc_deg = np.rad2deg(roll_acc)
roll_gyro_deg = np.rad2deg(roll_gyro_only)
roll_fused_deg = np.rad2deg(roll_fused)

pitch_acc_deg = np.rad2deg(pitch_acc)
pitch_gyro_deg = np.rad2deg(pitch_gyro_only)
pitch_fused_deg = np.rad2deg(pitch_fused)

yaw_raw_deg = np.rad2deg(yaw_mag_raw)
yaw_comp_deg = np.rad2deg(yaw_mag_comp)
yaw_gyro_deg = np.rad2deg(yaw_gyro_only)
yaw_fused_deg = np.rad2deg(yaw_fused)

rmse = lambda est, ref: np.sqrt(np.mean((est - ref) ** 2))
yaw_rmse = lambda est, ref: np.sqrt(np.mean(np.rad2deg(wrap_pi(np.deg2rad(est - ref))) ** 2))

print("--- RMSE Summary ---")
print(f"Roll  | Acc: {rmse(roll_acc_deg, roll_true_deg):.2f} deg | Gyro: {rmse(roll_gyro_deg, roll_true_deg):.2f} deg | Fused: {rmse(roll_fused_deg, roll_true_deg):.2f} deg")
print(f"Pitch | Acc: {rmse(pitch_acc_deg, pitch_true_deg):.2f} deg | Gyro: {rmse(pitch_gyro_deg, pitch_true_deg):.2f} deg | Fused: {rmse(pitch_fused_deg, pitch_true_deg):.2f} deg")
print(f"Yaw   | Raw Mag: {yaw_rmse(yaw_raw_deg, yaw_true_deg):.2f} deg | Tilt-Comp Mag: {yaw_rmse(yaw_comp_deg, yaw_true_deg):.2f} deg | Gyro: {rmse(yaw_gyro_deg, yaw_true_deg):.2f} deg | Fused: {yaw_rmse(yaw_fused_deg, yaw_true_deg):.2f} deg")

cutoff_deg = 30.0
acc_trip = (np.abs(pitch_acc_deg) >= cutoff_deg) | (np.abs(roll_acc_deg) >= cutoff_deg)
fused_trip = (np.abs(pitch_fused_deg) >= cutoff_deg) | (np.abs(roll_fused_deg) >= cutoff_deg)
true_danger = (np.abs(pitch_true_deg) >= cutoff_deg) | (np.abs(roll_true_deg) >= cutoff_deg)
flat_or_gravel = t < 17.0

def first_time(mask):
    idx = np.flatnonzero(mask)
    return f"{t[idx[0]]:.2f} s" if len(idx) > 0 else "None"

print(f"\n--- {cutoff_deg:.0f} deg Tilt Safety Cutoff ---")
print(f"Accel-only false alarms before hill (t < 17 s): {(acc_trip & flat_or_gravel).sum()} (first at {first_time(acc_trip & flat_or_gravel)})")
print(f"Fused false alarms before hill (t < 17 s)     : {(fused_trip & flat_or_gravel).sum()} (first at {first_time(fused_trip & flat_or_gravel)})")
print(f"First real hill trigger (true / fused)        : {first_time(true_danger)} / {first_time(fused_trip & ~flat_or_gravel)}")

# --- 8. Plot Roll, Pitch, and Yaw ---
fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)

axes[0].plot(t, roll_acc_deg, color="tab:orange", alpha=0.45, label="Accel only")
axes[0].plot(t, roll_gyro_deg, color="tab:red", linestyle="--", label="Gyro only (drifts)")
axes[0].plot(t, roll_fused_deg, color="tab:blue", linewidth=1.8, label=f"Fused (alpha={alpha})")
axes[0].plot(t, roll_true_deg, "k:", linewidth=1.8, label="True Roll")
axes[0].set_ylabel("Roll (deg)")
axes[0].set_title("Day 2: 3-Axis AGV Orientation (Roll, Pitch & Tilt-Compensated Yaw)")

axes[1].plot(t, pitch_acc_deg, color="tab:orange", alpha=0.45, label="Accel only")
axes[1].plot(t, pitch_gyro_deg, color="tab:red", linestyle="--", label="Gyro only (drifts)")
axes[1].plot(t, pitch_fused_deg, color="tab:blue", linewidth=1.8, label=f"Fused (alpha={alpha})")
axes[1].plot(t, pitch_true_deg, "k:", linewidth=1.8, label="True Pitch")
axes[1].axhline(cutoff_deg, color="crimson", linestyle="-.", linewidth=1.0, label="30 deg cutoff")
axes[1].axhline(-cutoff_deg, color="crimson", linestyle="-.", linewidth=1.0)
axes[1].set_ylabel("Pitch (deg)")

axes[2].plot(t, yaw_raw_deg, color="tab:purple", alpha=0.55, label="Raw Mag (no tilt comp)")
axes[2].plot(t, yaw_comp_deg, color="tab:orange", alpha=0.5, label="Tilt-Comp Mag")
axes[2].plot(t, yaw_gyro_deg, color="tab:red", linestyle="--", label="Gyro only (drifts)")
axes[2].plot(t, yaw_fused_deg, color="tab:blue", linewidth=1.8, label=f"Fused (alpha={alpha_yaw})")
axes[2].plot(t, yaw_true_deg, "k:", linewidth=1.8, label="True Yaw")
axes[2].set_ylabel("Yaw (deg)")
axes[2].set_xlabel("Time (s)")

for idx, ax in enumerate(axes):
    ax.axvspan(11.0, 11.6, color="gold", alpha=0.16, label="Hard brake" if idx == 1 else None)
    ax.axvspan(12.5, 16.5, color="brown", alpha=0.10, label="Gravel patch" if idx == 1 else None)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.5, ncol=3)

plt.tight_layout()
plt.show()