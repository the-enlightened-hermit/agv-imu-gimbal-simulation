import numpy as np
import matplotlib.pyplot as plt

rng= np.random.default_rng(42)
dt = 0.01
t= np.arange(0,25.0,dt)
n = len(t)
g = 9.81

def smooth_ramp(time, t_start, t_end, y_start, y_end):
    u = np.clip((time - t_start)/(t_end-t_start),0.0,1.0)
    return y_start + (y_end - y_start)* 0.5*(1.0 -np.cos(np.pi*u))
pitch_true_deg =np.zeros(n)
for i, ti in enumerate(t):
    if 3.0 <= ti<5.0:
        pitch_true_deg[i] = smooth_ramp(ti, 3.0, 5.0, 0.0, 15.0)
    elif 5.0 <=ti< 9.0:
        pitch_true_deg[i] = 15.0
    elif 9.0<= ti< 11.0:
        pitch_true_deg[i]= smooth_ramp(ti,9.0,11.0,15.0,0.0)
    elif 17.0<= ti< 19.0:
        pitch_true_deg[i]= smooth_ramp(ti,17.0,19.0,0.0,35.0)
    elif 19.0<= ti< 21.0:
        pitch_true_deg[i]= 35.0
    elif 21.0<= ti< 23.0:
        pitch_true_deg[i]= smooth_ramp(ti,21.0,23.0,35.0,0.0)

pitch_true = np.deg2rad(pitch_true_deg)
pitch_rate_true = np.gradient(pitch_true,dt)


a_lin_x = np.zeros(n)
a_lin_x[(t >= 11.0) & (t < 11.6)] = -2.5        # m/s^2 backward accel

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


alpha = 0.992   # Try changing this to 0.95, 0.98, or 0.995!

pitch_gyro_only = np.zeros(n)
pitch_fused = np.zeros(n)

for k in range(1, n):
    pitch_gyro_only[k] = pitch_gyro_only[k - 1] + gyro_meas[k] * dt

    gyro_step = pitch_fused[k - 1] + gyro_meas[k] * dt
    pitch_fused[k] = alpha * gyro_step + (1.0 - alpha) * pitch_acc[k]


acc_deg = np.rad2deg(pitch_acc)
gyro_deg = np.rad2deg(pitch_gyro_only)
fused_deg = np.rad2deg(pitch_fused)

rmse = lambda est: np.sqrt(np.mean((est - pitch_true_deg) ** 2))
print(f"RMSE Accelerometer only  : {rmse(acc_deg):.2f} deg")
print(f"RMSE Gyroscope only      : {rmse(gyro_deg):.2f} deg")
print(f"RMSE Fused (alpha={alpha}) : {rmse(fused_deg):.2f} deg")

plt.figure(figsize=(11, 5.5))
plt.plot(t, acc_deg, color="tab:orange", alpha=0.5, label="Accelerometer only (tricked by brake/gravel)")
plt.plot(t, gyro_deg, color="tab:red", linestyle="--", label="Gyroscope only (drifts)")
plt.plot(t, fused_deg, color="tab:blue", linewidth=2, label=f"Complementary Filter (alpha={alpha})")
plt.plot(t, pitch_true_deg, color="black", linestyle=":", linewidth=2, label="True Pitch")

plt.axhline(15, color="gray", linewidth=0.8, linestyle="-.")
plt.axhline(30, color="crimson", linewidth=1.0, linestyle="-.", label="30 deg safety cutoff")
plt.axvspan(11.0, 11.6, color="gold", alpha=0.18, label="Hard brake (-2.5 m/s^2)")
plt.axvspan(12.5, 16.5, color="brown", alpha=0.12, label="Gravel patch")

plt.xlabel("Time (s)")
plt.ylabel("Pitch angle (deg)")
plt.title("Day 1: AGV Pitch Estimation (100 Hz IMU Simulation)")
plt.legend(loc="upper left", fontsize=8)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()