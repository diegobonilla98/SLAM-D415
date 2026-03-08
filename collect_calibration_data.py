import sys
import os
import time
import json
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_thread import GeminiThread, IMUSample
from depth_processor import DepthProcessor
from visual_odometry import VisualOdometry
from so3_utils import so3_exp, so3_log

SAVE_DIR = Path("Log") / "calibration"
STATIC_SECONDS = 10.0
ROTATION_SECONDS = 15.0


def sep(title):
    print(f"\n{'=' * 65}")
    print(f"  {title}")
    print(f"{'=' * 65}")


def wait_enter(msg):
    input(f"\n>>> {msg}\n>>> Press ENTER to begin...")


def make_vo(K, dist, w, h, use_undistort, min_depth=0.25, max_depth=6.0):
    if use_undistort:
        return VisualOdometry(
            camera_matrix=K, dist_coeffs=dist, vo_image_size=(w, h),
            min_depth=min_depth, max_depth=max_depth,
        )
    return VisualOdometry(camera_matrix=K, min_depth=min_depth, max_depth=max_depth)


def replay_vo(frames, vo, depth_proc):
    vo.reset()
    results = []
    for gray, depth_u16, ds in frames:
        depth_m, valid, w_z = depth_proc.process(depth_u16, ds)
        g = vo.undistort(gray)
        d = vo.remap_depth(depth_m)
        r = vo.compute(g, d)
        results.append({
            'success': r.success,
            'n_inliers': r.n_inliers,
            'inlier_ratio': r.inlier_ratio,
            'rmse': r.reproj_rmse,
            'confidence': r.confidence,
            'track_count': r.track_count,
            'pos': r.T_WC[:3, 3].tolist(),
            'R': r.T_WC[:3, :3].tolist(),
        })
    return results


def summarize_vo(results, label):
    ok = [r for r in results if r['success']]
    n_total = len(results)
    n_ok = len(ok)
    if n_ok == 0:
        print(f"  {label}: {n_ok}/{n_total} success (0%) -- TOTAL FAILURE")
        return

    rmse_arr = np.array([r['rmse'] for r in ok])
    inl_arr = np.array([r['n_inliers'] for r in ok])
    conf_arr = np.array([r['confidence'] for r in ok])
    pos_arr = np.array([r['pos'] for r in ok])
    drift = np.linalg.norm(pos_arr[-1] - pos_arr[0]) if len(pos_arr) > 1 else 0

    total_rot_deg = 0.0
    for i in range(1, len(ok)):
        R_prev = np.array(ok[i - 1]['R'])
        R_curr = np.array(ok[i]['R'])
        cos_a = np.clip((np.trace(R_prev.T @ R_curr) - 1) / 2, -1, 1)
        total_rot_deg += np.degrees(np.arccos(cos_a))

    zero_inlier = sum(1 for r in results if r['n_inliers'] == 0)

    print(f"  {label}:")
    print(f"    success       : {n_ok}/{n_total} ({100 * n_ok / n_total:.0f}%)")
    print(f"    zero-inlier   : {zero_inlier} frames")
    print(f"    inliers       : mean={inl_arr.mean():.0f}  min={inl_arr.min()}  max={inl_arr.max()}")
    print(f"    rmse          : mean={rmse_arr.mean():.2f}  min={rmse_arr.min():.2f}  max={rmse_arr.max():.2f}")
    print(f"    confidence    : mean={conf_arr.mean():.3f}  min={conf_arr.min():.3f}")
    print(f"    position drift: {drift:.4f} m")
    print(f"    total rotation: {total_rot_deg:.1f} deg")


def integrate_gyro(imu_samples, bias=None):
    gyros = [(s.t_us, np.array(s.xyz)) for s in imu_samples if s.kind == "gyro"]
    if len(gyros) < 2:
        return np.eye(3), []
    if bias is None:
        bias = np.zeros(3)
    R = np.eye(3)
    trajectory = [(gyros[0][0], R.copy())]
    for i in range(1, len(gyros)):
        dt = (gyros[i][0] - gyros[i - 1][0]) * 1e-6
        if dt <= 0 or dt > 0.1:
            continue
        omega = gyros[i][1] - bias
        R = R @ so3_exp(omega * dt)
        trajectory.append((gyros[i][0], R.copy()))
    return R, trajectory


def flush_cam(cam, duration=0.5):
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration:
        cam.pop_next_rgbd()
        time.sleep(0.01)


def capture_frames(cam, duration, with_imu=False):
    flush_cam(cam, 0.3)
    frames = []
    imu_all = []
    last_t_us = 0
    t_start = time.monotonic()
    while time.monotonic() - t_start < duration:
        rgbd = cam.pop_next_rgbd()
        if rgbd is None:
            time.sleep(0.002)
            continue
        gray = cv2.cvtColor(rgbd.color_bgr, cv2.COLOR_BGR2GRAY)
        frames.append((gray, rgbd.depth_u16.copy(), rgbd.depth_scale))
        if with_imu:
            t_us = rgbd.t_us
            if last_t_us > 0:
                imu = cam.get_imu_between(last_t_us, t_us)
            else:
                imu = cam.get_all_imu_up_to(t_us)
            imu_all.extend(imu)
            last_t_us = t_us
        n = len(frames)
        if n % 30 == 0:
            print(f"    captured {n} frames...", end='\r')
    print(f"    captured {len(frames)} frames total    ")
    return frames, imu_all


def main():
    save_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = SAVE_DIR / save_ts
    save_path.mkdir(parents=True, exist_ok=True)

    print("Starting Gemini 2L...")
    cam = GeminiThread()
    cam.start()
    time.sleep(2.0)

    calib = cam.get_calibration(timeout=10.0)
    ci = calib.color_intrinsic
    cd = calib.color_distortion
    w = calib.color_width
    h = calib.color_height

    K = np.array([[ci.fx, 0, ci.cx], [0, ci.fy, ci.cy], [0, 0, 1]], dtype=np.float64)

    dist = np.zeros(5, dtype=np.float64)
    dist_full = {}
    if cd is not None:
        for attr in ['k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6']:
            if hasattr(cd, attr):
                val = float(getattr(cd, attr))
                dist_full[attr] = val
        dist[0] = dist_full.get('k1', 0.0)
        dist[1] = dist_full.get('k2', 0.0)
        dist[2] = dist_full.get('p1', 0.0)
        dist[3] = dist_full.get('p2', 0.0)
        dist[4] = dist_full.get('k3', 0.0)

    depth_scale = 0.001
    for _ in range(30):
        rgbd = cam.pop_next_rgbd()
        if rgbd is not None:
            depth_scale = rgbd.depth_scale
            break
        time.sleep(0.05)

    depth_proc = DepthProcessor()

    sensor_info = {
        'color_size': [w, h],
        'depth_size': [calib.depth_width, calib.depth_height],
        'K': K.tolist(),
        'dist_coeffs_5': dist.tolist(),
        'dist_coeffs_full': dist_full,
        'depth_scale': depth_scale,
        'hw_d2c': calib.hw_d2c,
    }

    sep("PART 1: SENSOR INFORMATION")
    print(f"  color size      : {w}x{h}")
    print(f"  depth size      : {calib.depth_width}x{calib.depth_height}")
    print(f"  depth_scale     : {depth_scale}")
    print(f"  hw_d2c          : {calib.hw_d2c}")
    print(f"  fx={ci.fx:.2f}  fy={ci.fy:.2f}  cx={ci.cx:.2f}  cy={ci.cy:.2f}")
    print(f"  distortion coeffs:")
    for k, v in dist_full.items():
        flag = " <-- SUSPICIOUS" if k == 'k1' and abs(v) > 0.5 else ""
        print(f"    {k} = {v:+.6f}{flag}")

    if cd is not None:
        for attr in ['model', 'type', 'distortion_model', 'distortionModel']:
            if hasattr(cd, attr):
                print(f"  distortion model type: {getattr(cd, attr)}")

    if abs(dist[0]) > 0.5:
        print(f"\n  *** WARNING: |k1|={abs(dist[0]):.3f} is extremely large. ***")
        print(f"  Possible explanations:")
        print(f"    1. Camera uses equidistant/fisheye model, not Brown-Conrady")
        print(f"    2. SDK reports distortion in a non-standard format")
        print(f"  The rotation test below will determine if undistortion helps or hurts.")

    sep("PART 2: IMU CHARACTERIZATION (keep camera STILL)")
    wait_enter("Place camera on a stable surface, keep PERFECTLY STILL")

    flush_cam(cam)
    accels = []
    gyros = []
    last_t_us = 0
    t_start = time.monotonic()
    while time.monotonic() - t_start < STATIC_SECONDS:
        rgbd = cam.pop_next_rgbd()
        if rgbd is None:
            time.sleep(0.002)
            continue
        t_us = rgbd.t_us
        imu = cam.get_all_imu_up_to(t_us) if last_t_us == 0 else cam.get_imu_between(last_t_us, t_us)
        for s in imu:
            if s.kind == "accel":
                accels.append(s.xyz)
            elif s.kind == "gyro":
                gyros.append(s.xyz)
        last_t_us = t_us

    acc_arr = np.array(accels, dtype=np.float64)
    gyr_arr = np.array(gyros, dtype=np.float64)
    acc_mean = acc_arr.mean(axis=0)
    acc_std = acc_arr.std(axis=0)
    gyr_mean = gyr_arr.mean(axis=0)
    gyr_std = gyr_arr.std(axis=0)
    imu_rate = len(accels) / STATIC_SECONDS

    print(f"  accel count     : {len(accels)}  ({imu_rate:.0f} Hz)")
    print(f"  accel mean      : [{acc_mean[0]:+.4f}, {acc_mean[1]:+.4f}, {acc_mean[2]:+.4f}]")
    print(f"  accel std       : [{acc_std[0]:.5f}, {acc_std[1]:.5f}, {acc_std[2]:.5f}]")
    print(f"  accel norm      : {np.linalg.norm(acc_mean):.4f} m/s²  (expect ~9.81)")
    print(f"  gyro count      : {len(gyros)}")
    print(f"  gyro mean (bias): [{gyr_mean[0]:+.5f}, {gyr_mean[1]:+.5f}, {gyr_mean[2]:+.5f}] rad/s")
    print(f"  gyro std        : [{gyr_std[0]:.5f}, {gyr_std[1]:.5f}, {gyr_std[2]:.5f}]")

    acc_nd = acc_std / np.sqrt(imu_rate)
    gyr_nd = gyr_std / np.sqrt(imu_rate)
    print(f"  accel noise dens: {np.mean(acc_nd):.6f} m/s²/√Hz")
    print(f"  gyro noise dens : {np.mean(gyr_nd):.6f} rad/s/√Hz")

    imu_data = {
        'n_accel': len(accels), 'n_gyro': len(gyros), 'rate_hz': imu_rate,
        'accel_mean': acc_mean.tolist(), 'accel_std': acc_std.tolist(),
        'gyro_mean': gyr_mean.tolist(), 'gyro_std': gyr_std.tolist(),
        'accel_noise_density': acc_nd.tolist(), 'gyro_noise_density': gyr_nd.tolist(),
    }

    sep("PART 3: DEPTH VALIDATION")
    depth_stats = []
    for _ in range(10):
        rgbd = cam.pop_next_rgbd()
        if rgbd is None:
            time.sleep(0.05)
            continue
        du16 = rgbd.depth_u16
        nz = du16[du16 > 0]
        depth_stats.append({
            'min': int(du16.min()), 'max': int(du16.max()),
            'median': float(np.median(nz)) if len(nz) > 0 else 0,
            'nonzero_frac': float(np.count_nonzero(du16) / du16.size),
        })

    if depth_stats:
        d = depth_stats[-1]
        print(f"  raw depth min/max  : {d['min']} / {d['max']}")
        print(f"  raw median         : {d['median']:.0f}  -> {d['median'] * depth_scale:.3f} m")
        print(f"  nonzero fraction   : {d['nonzero_frac']:.3f}")

    sep("PART 4: VO COMPARISON - STATIC (keep camera still)")
    print("  Capturing 5s of static frames...")
    static_frames, _ = capture_frames(cam, 5.0)

    vo_noud = make_vo(K, dist, w, h, False)
    static_noud = replay_vo(static_frames, vo_noud, depth_proc)
    summarize_vo(static_noud, "WITHOUT undistortion (static)")

    vo_ud = make_vo(K, dist, w, h, True)
    static_ud = replay_vo(static_frames, vo_ud, depth_proc)
    summarize_vo(static_ud, "WITH undistortion (static)")

    sep("PART 5: VO COMPARISON - ROTATION")
    wait_enter("SLOWLY rotate the camera ~90° in any direction and back over 15 seconds")

    print("  Capturing rotation frames + IMU...")
    rot_frames, rot_imu = capture_frames(cam, ROTATION_SECONDS, with_imu=True)

    vo_noud = make_vo(K, dist, w, h, False)
    rot_noud = replay_vo(rot_frames, vo_noud, depth_proc)
    summarize_vo(rot_noud, "WITHOUT undistortion (rotation)")

    vo_ud = make_vo(K, dist, w, h, True)
    rot_ud = replay_vo(rot_frames, vo_ud, depth_proc)
    summarize_vo(rot_ud, "WITH undistortion (rotation)")

    sep("PART 6: IMU vs VO ROTATION COMPARISON")

    R_imu_final, imu_rots = integrate_gyro(rot_imu, bias=gyr_mean)
    imu_total_deg = np.degrees(np.arccos(np.clip((np.trace(R_imu_final) - 1) / 2, -1, 1)))

    better_rot = rot_noud if sum(r['success'] for r in rot_noud) >= sum(r['success'] for r in rot_ud) else rot_ud
    ok_frames = [r for r in better_rot if r['success']]

    if len(ok_frames) >= 2:
        R_vo_first = np.array(ok_frames[0]['R'])
        R_vo_last = np.array(ok_frames[-1]['R'])
        R_vo_delta = R_vo_first.T @ R_vo_last
        vo_total_deg = np.degrees(np.arccos(np.clip((np.trace(R_vo_delta) - 1) / 2, -1, 1)))

        R_mismatch = R_imu_final.T @ R_vo_delta
        mismatch_deg = np.degrees(np.arccos(np.clip((np.trace(R_mismatch) - 1) / 2, -1, 1)))

        print(f"  IMU total rotation  : {imu_total_deg:.1f}°")
        print(f"  VO  total rotation  : {vo_total_deg:.1f}°")
        print(f"  IMU-VO mismatch     : {mismatch_deg:.1f}°")

        if mismatch_deg > 5.0:
            phi = so3_log(R_mismatch)
            print(f"\n  *** IMU-Camera frames are NOT aligned (mismatch > 5°) ***")
            print(f"  Rotation offset: [{np.degrees(phi[0]):.1f}°, {np.degrees(phi[1]):.1f}°, {np.degrees(phi[2]):.1f}°]")
            print(f"  T_IC needs calibration (currently identity).")
        else:
            print(f"  T_IC ≈ identity is acceptable for this camera.")
    else:
        print(f"  IMU total rotation  : {imu_total_deg:.1f}°")
        print(f"  VO: insufficient successful frames for comparison")

    sep("PART 7: FEATURE TRACKING DURING ROTATION")
    vo_track = make_vo(K, dist, w, h, False)
    vo_track.reset()
    track_data = []
    for gray, du16, ds in rot_frames:
        depth_m, valid, w_z = depth_proc.process(du16, ds)
        g = vo_track.undistort(gray)
        d = vo_track.remap_depth(depth_m)
        r = vo_track.compute(g, d)
        track_data.append({
            'track_count': r.track_count,
            'n_inliers': r.n_inliers,
            'rmse': r.reproj_rmse,
            'used_keyframe': r.used_keyframe,
            'used_prev_fallback': r.used_prev_fallback,
        })

    tc = np.array([d['track_count'] for d in track_data])
    inl = np.array([d['n_inliers'] for d in track_data])
    zero_inl = np.sum(inl == 0)
    print(f"  frames             : {len(rot_frames)}")
    print(f"  track_count        : mean={tc.mean():.0f}  min={tc.min()}")
    print(f"  inliers            : mean={inl.mean():.0f}  min={inl.min()}")
    print(f"  zero-inlier frames : {zero_inl}  ({100 * zero_inl / len(rot_frames):.0f}%)")
    print(f"  keyframe used      : {sum(d['used_keyframe'] for d in track_data)}")
    print(f"  prev fallback used : {sum(d['used_prev_fallback'] for d in track_data)}")

    sep("SUMMARY & RECOMMENDATIONS")

    ok_noud_rot = sum(1 for r in rot_noud if r['success'])
    ok_ud_rot = sum(1 for r in rot_ud if r['success'])
    n_rot = len(rot_noud)
    rmse_noud_mean = np.mean([r['rmse'] for r in rot_noud if r['success']]) if ok_noud_rot > 0 else float('inf')
    rmse_ud_mean = np.mean([r['rmse'] for r in rot_ud if r['success']]) if ok_ud_rot > 0 else float('inf')
    inl_noud_mean = np.mean([r['n_inliers'] for r in rot_noud if r['success']]) if ok_noud_rot > 0 else 0
    inl_ud_mean = np.mean([r['n_inliers'] for r in rot_ud if r['success']]) if ok_ud_rot > 0 else 0

    print(f"\n  ROTATION TRACKING COMPARISON:")
    print(f"  {'Mode':<25s} {'Success':>10s} {'Mean RMSE':>10s} {'Mean Inl':>10s}")
    print(f"  {'-' * 55}")
    print(f"  {'Without undistortion':<25s} {ok_noud_rot:>6d}/{n_rot:<3d} {rmse_noud_mean:>10.2f} {inl_noud_mean:>10.0f}")
    print(f"  {'With undistortion':<25s} {ok_ud_rot:>6d}/{n_rot:<3d} {rmse_ud_mean:>10.2f} {inl_ud_mean:>10.0f}")

    undist_verdict = "unknown"
    if ok_noud_rot > ok_ud_rot * 1.1 or (rmse_noud_mean < rmse_ud_mean * 0.85 and ok_noud_rot >= ok_ud_rot):
        undist_verdict = "disable"
        print(f"\n  >>> DISABLE undistortion <<<")
        print(f"  The distortion model (k1={dist[0]:.3f}) is incorrect or harmful.")
        print(f"  Action: pass dist_coeffs=None to VisualOdometry.")
    elif ok_ud_rot > ok_noud_rot * 1.1:
        undist_verdict = "enable"
        print(f"\n  >>> KEEP undistortion enabled <<<")
    else:
        undist_verdict = "neutral"
        print(f"\n  Both modes perform similarly. Undistortion has marginal impact.")

    print(f"\n  RECOMMENDED ESKF NOISE PARAMETERS:")
    sg = float(np.mean(gyr_std))
    sa = float(np.mean(acc_std))
    print(f"    sigma_gyro  = {sg:.6f}")
    print(f"    sigma_accel = {sa:.6f}")
    print(f"    sigma_bg    = {sg * 0.01:.8f}")
    print(f"    sigma_ba    = {sa * 0.01:.8f}")

    sep("SAVING DATA")

    report = {
        'timestamp': save_ts,
        'sensor_info': sensor_info,
        'imu': imu_data,
        'depth_stats': depth_stats,
        'static_noundist': static_noud,
        'static_undist': static_ud,
        'rotation_noundist': rot_noud,
        'rotation_undist': rot_ud,
        'feature_tracking': track_data,
        'undist_verdict': undist_verdict,
    }

    with open(save_path / "report.json", 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  report.json saved")

    np.savez_compressed(save_path / "imu_static.npz", accels=acc_arr, gyros=gyr_arr)
    print(f"  imu_static.npz saved")

    rot_imu_a = [(s.t_us, s.xyz) for s in rot_imu if s.kind == "accel"]
    rot_imu_g = [(s.t_us, s.xyz) for s in rot_imu if s.kind == "gyro"]
    np.savez_compressed(
        save_path / "imu_rotation.npz",
        accel_t=np.array([x[0] for x in rot_imu_a]),
        accel_xyz=np.array([x[1] for x in rot_imu_a]),
        gyro_t=np.array([x[0] for x in rot_imu_g]),
        gyro_xyz=np.array([x[1] for x in rot_imu_g]),
    )
    print(f"  imu_rotation.npz saved")

    cam.stop()
    print(f"\n  All data saved to {save_path}/")
    print(f"\n  Run analyse_calibration_data.py to process the results.")
    print(f"\nDone.")


if __name__ == "__main__":
    main()
