import sys
import time
import cv2
import numpy as np

sys.path.insert(0, "..")
from camera_thread import GeminiThread, IMUSample
from depth_processor import DepthProcessor
from visual_odometry import VisualOdometry

DIAG_SECONDS = 5.0

cam = GeminiThread()
print("Starting Gemini 2L...")
cam.start()
time.sleep(2.0)

calib = cam.get_calibration(timeout=10.0)
if calib is None:
    print("FATAL: no calibration received after 10s")
    cam.stop()
    sys.exit(1)

ci = calib.color_intrinsic
cd = calib.color_distortion

print("\n=== CALIBRATION ===")
print(f"  color size     : {calib.color_width}x{calib.color_height}")
print(f"  depth size     : {calib.depth_width}x{calib.depth_height}")
print(f"  depth_scale    : {calib.depth_scale}")
print(f"  hw_d2c         : {calib.hw_d2c}")

print(f"\n  color intrinsic:")
print(f"    fx={ci.fx:.2f}  fy={ci.fy:.2f}  cx={ci.cx:.2f}  cy={ci.cy:.2f}")

if cd is not None:
    k1 = getattr(cd, 'k1', 0)
    k2 = getattr(cd, 'k2', 0)
    p1 = getattr(cd, 'p1', 0)
    p2 = getattr(cd, 'p2', 0)
    k3 = getattr(cd, 'k3', 0)
    print(f"  color distortion: k1={k1:.6f} k2={k2:.6f} p1={p1:.6f} p2={p2:.6f} k3={k3:.6f}")
else:
    print("  color distortion: None")

print(f"\n=== RAW DEPTH SCALE TEST ===")
rgbd = None
for _ in range(60):
    rgbd = cam.pop_next_rgbd()
    if rgbd is not None:
        break
    time.sleep(0.05)

if rgbd is None:
    print("  FATAL: no RGBD frame received")
    cam.stop()
    sys.exit(1)

raw = rgbd.depth_u16
print(f"  depth_u16 shape  : {raw.shape}")
print(f"  depth_u16 dtype  : {raw.dtype}")
nonzero = raw[raw > 0]
if len(nonzero) > 0:
    print(f"  depth_u16 min    : {np.min(nonzero)}")
    print(f"  depth_u16 max    : {np.max(nonzero)}")
    print(f"  depth_u16 median : {np.median(nonzero):.0f}")
    print(f"  depth_u16 mean   : {np.mean(nonzero):.0f}")
    print(f"  nonzero fraction : {len(nonzero) / raw.size:.3f}")
else:
    print("  depth_u16: ALL ZEROS")

print(f"\n  SDK depth_scale from frame: {rgbd.depth_scale}")
print(f"  Stored depth_scale (after normalize): {calib.depth_scale}")

depth_as_mm = raw.astype(np.float32) * rgbd.depth_scale
nz_mm = depth_as_mm[depth_as_mm > 0]
if len(nz_mm) > 0:
    print(f"\n  raw * sdk_scale -> median={np.median(nz_mm):.1f}  mean={np.mean(nz_mm):.1f}  (should be mm if SDK scale converts to mm)")

depth_as_m_001 = raw.astype(np.float32) * 0.001
nz_m = depth_as_m_001[depth_as_m_001 > 0]
if len(nz_m) > 0:
    print(f"  raw * 0.001    -> median={np.median(nz_m):.3f}m  mean={np.mean(nz_m):.3f}m  (should be meters if raw is mm)")

depth_as_m_scale = raw.astype(np.float32) * calib.depth_scale
nz_ms = depth_as_m_scale[depth_as_m_scale > 0]
if len(nz_ms) > 0:
    print(f"  raw * stored   -> median={np.median(nz_ms):.3f}m  mean={np.mean(nz_ms):.3f}m  (this is what pipeline uses)")

print(f"\n=== IMU READINGS (stationary, {DIAG_SECONDS:.0f}s) ===")
print("  Keep camera STILL on a stable surface.")
time.sleep(0.5)

imu_start = time.monotonic()
accel_samples = []
gyro_samples = []
while time.monotonic() - imu_start < DIAG_SECONDS:
    r = cam.pop_next_rgbd()
    if r is not None:
        chunk = cam.get_all_imu_up_to(r.t_us)
        for s in chunk:
            if s.kind == "accel":
                accel_samples.append(s.xyz)
            elif s.kind == "gyro":
                gyro_samples.append(s.xyz)
    time.sleep(0.01)

if len(accel_samples) > 10:
    acc = np.array(accel_samples, dtype=np.float64)
    print(f"  accel count: {len(acc)}")
    print(f"  accel mean : [{acc[:,0].mean():+8.4f}, {acc[:,1].mean():+8.4f}, {acc[:,2].mean():+8.4f}]")
    print(f"  accel std  : [{acc[:,0].std():.5f}, {acc[:,1].std():.5f}, {acc[:,2].std():.5f}]")
    print(f"  accel norm : {np.linalg.norm(acc.mean(axis=0)):.4f}  (expect ~9.81 if m/s^2)")
else:
    print(f"  accel: only {len(accel_samples)} samples")

if len(gyro_samples) > 10:
    gyr = np.array(gyro_samples, dtype=np.float64)
    print(f"  gyro count : {len(gyr)}")
    print(f"  gyro mean  : [{gyr[:,0].mean():+8.5f}, {gyr[:,1].mean():+8.5f}, {gyr[:,2].mean():+8.5f}]")
    print(f"  gyro std   : [{gyr[:,0].std():.5f}, {gyr[:,1].std():.5f}, {gyr[:,2].std():.5f}]")
    print(f"  gyro norm  : {np.linalg.norm(gyr.mean(axis=0)):.5f}  (expect ~0 at rest, rad/s)")
else:
    print(f"  gyro: only {len(gyro_samples)} samples")

print(f"\n=== PURE VO TEST (no ESKF, {DIAG_SECONDS:.0f}s) ===")
K = np.array([[ci.fx, 0, ci.cx], [0, ci.fy, ci.cy], [0, 0, 1]], dtype=np.float64)
dp = DepthProcessor(min_depth_m=0.25, max_depth_m=6.0)
vo = VisualOdometry(camera_matrix=K, min_depth=0.25, max_depth=6.0)

vo_start = time.monotonic()
vo_count = 0
vo_ok_count = 0
vo_last_pos = np.zeros(3)

while time.monotonic() - vo_start < DIAG_SECONDS:
    rgbd = cam.pop_next_rgbd()
    if rgbd is None:
        time.sleep(0.005)
        continue

    depth_m, valid, w_z = dp.process(rgbd.depth_u16, rgbd.depth_scale)
    gray = cv2.cvtColor(rgbd.color_bgr, cv2.COLOR_BGR2GRAY)

    vo_result = vo.compute(gray, depth_m)
    vo_count += 1

    if vo_result.success:
        vo_ok_count += 1
        pos = vo_result.T_WC[:3, 3]
        drift = np.linalg.norm(pos)
        if vo_count % 10 == 0 or vo_count <= 5:
            print(
                f"  [{vo_count:4d}] OK  inl={vo_result.n_inliers:3d}  "
                f"ratio={vo_result.inlier_ratio:.2f}  rmse={vo_result.reproj_rmse:.2f}  "
                f"conf={vo_result.confidence:.3f}  pos=[{pos[0]:+.4f} {pos[1]:+.4f} {pos[2]:+.4f}]  "
                f"drift={drift:.4f}m"
            )
        vo_last_pos = pos
    else:
        if vo_count <= 5:
            print(f"  [{vo_count:4d}] FAIL  (n_inliers={vo_result.n_inliers}  track={vo_result.track_count})")

print(f"\n  VO total={vo_count}  success={vo_ok_count}  rate={100*vo_ok_count/max(1,vo_count):.0f}%")
print(f"  final pos=[{vo_last_pos[0]:+.4f} {vo_last_pos[1]:+.4f} {vo_last_pos[2]:+.4f}]")
print(f"  final drift={np.linalg.norm(vo_last_pos):.4f}m")

print(f"\n=== DEPTH VALID FRACTION ===")
depth_fracs = []
for _ in range(30):
    rgbd = cam.pop_next_rgbd()
    if rgbd is None:
        time.sleep(0.05)
        continue
    depth_m, valid, _ = dp.process(rgbd.depth_u16, rgbd.depth_scale)
    frac = np.count_nonzero(depth_m) / depth_m.size
    depth_fracs.append(frac)

if depth_fracs:
    print(f"  valid fraction: mean={np.mean(depth_fracs):.3f}  min={np.min(depth_fracs):.3f}  max={np.max(depth_fracs):.3f}")
else:
    print("  no depth frames")

cam.stop()
print("\nDone.")
