import sys
import json
import glob
import numpy as np
from pathlib import Path

sys.path.insert(0, ".")
from so3_utils import so3_exp, so3_log


def sep(title):
    print(f"\n{'=' * 65}")
    print(f"  {title}")
    print(f"{'=' * 65}")


def find_latest_report():
    base = Path("Log") / "calibration"
    if not base.exists():
        return None
    candidates = sorted(base.iterdir(), reverse=True)
    for c in candidates:
        rp = c / "report.json"
        if rp.exists():
            return c
    return None


def load_report(path):
    with open(path / "report.json") as f:
        return json.load(f)


def load_imu_static(path):
    p = path / "imu_static.npz"
    if not p.exists():
        return None, None
    d = np.load(p)
    return d['accels'], d['gyros']


def load_imu_rotation(path):
    p = path / "imu_rotation.npz"
    if not p.exists():
        return None
    return np.load(p)


def allan_variance_1d(data, rate_hz, max_clusters=100):
    n = len(data)
    if n < 10:
        return np.array([]), np.array([])
    taus = []
    avars = []
    cluster_sizes = np.unique(np.geomspace(1, n // 2, num=max_clusters).astype(int))
    for m in cluster_sizes:
        if m < 1 or m > n // 2:
            continue
        n_clusters = n // m
        if n_clusters < 2:
            continue
        clusters = data[:n_clusters * m].reshape(n_clusters, m).mean(axis=1)
        diff = np.diff(clusters)
        avar = 0.5 * np.mean(diff ** 2)
        taus.append(m / rate_hz)
        avars.append(avar)
    return np.array(taus), np.array(avars)


def estimate_tic_from_rotation(report, imu_rot_data):
    rot_results = report.get('rotation_noundist', [])
    ok = [r for r in rot_results if r['success']]
    if len(ok) < 2:
        print("  Insufficient VO data for T_IC estimation.")
        return None

    R_vo_first = np.array(ok[0]['R'])
    R_vo_last = np.array(ok[-1]['R'])
    R_vo_delta = R_vo_first.T @ R_vo_last

    if imu_rot_data is None:
        print("  No IMU rotation data available.")
        return None

    gyro_t = imu_rot_data['gyro_t']
    gyro_xyz = imu_rot_data['gyro_xyz']
    if len(gyro_t) < 2:
        print("  Insufficient gyro samples.")
        return None

    imu_info = report.get('imu', {})
    bias = np.array(imu_info.get('gyro_mean', [0, 0, 0]))

    R_imu = np.eye(3)
    for i in range(1, len(gyro_t)):
        dt = (gyro_t[i] - gyro_t[i - 1]) * 1e-6
        if dt <= 0 or dt > 0.1:
            continue
        omega = gyro_xyz[i] - bias
        R_imu = R_imu @ so3_exp(omega * dt)

    R_mismatch = R_imu.T @ R_vo_delta
    mismatch_deg = np.degrees(np.arccos(np.clip((np.trace(R_mismatch) - 1) / 2, -1, 1)))
    phi = so3_log(R_mismatch)

    print(f"  IMU total rotation    : {np.degrees(np.arccos(np.clip((np.trace(R_imu) - 1) / 2, -1, 1))):.1f}°")
    print(f"  VO  total rotation    : {np.degrees(np.arccos(np.clip((np.trace(R_vo_delta) - 1) / 2, -1, 1))):.1f}°")
    print(f"  Angular mismatch      : {mismatch_deg:.2f}°")
    print(f"  Mismatch axis-angle   : [{np.degrees(phi[0]):.2f}°, {np.degrees(phi[1]):.2f}°, {np.degrees(phi[2]):.2f}°]")

    if mismatch_deg > 3.0:
        R_IC = so3_exp(phi)
        T_IC = np.eye(4)
        T_IC[:3, :3] = R_IC
        print(f"\n  Estimated T_IC rotation (R_IC):")
        for row in R_IC:
            print(f"    [{row[0]:+.6f}, {row[1]:+.6f}, {row[2]:+.6f}]")
        print(f"\n  T_IC as 4x4:")
        for row in T_IC:
            print(f"    [{row[0]:+.6f}, {row[1]:+.6f}, {row[2]:+.6f}, {row[3]:+.6f}]")
        return T_IC
    else:
        print(f"  Mismatch is small (<3°). T_IC ≈ identity is acceptable.")
        return np.eye(4)


def main():
    data_path = find_latest_report()
    if data_path is None:
        print("No calibration data found in Log/calibration/.")
        print("Run collect_calibration_data.py first.")
        sys.exit(1)

    print(f"Loading data from: {data_path}")
    report = load_report(data_path)
    acc_static, gyr_static = load_imu_static(data_path)
    imu_rot = load_imu_rotation(data_path)

    sep("SENSOR INFORMATION")
    si = report['sensor_info']
    print(f"  Color: {si['color_size'][0]}x{si['color_size'][1]}")
    print(f"  Depth: {si['depth_size'][0]}x{si['depth_size'][1]}")
    print(f"  Depth scale: {si['depth_scale']}")
    print(f"  HW D2C: {si['hw_d2c']}")
    dist_full = si.get('dist_coeffs_full', {})
    for k, v in dist_full.items():
        print(f"  {k} = {v:+.6f}")

    sep("IMU NOISE ANALYSIS")
    imu_info = report.get('imu', {})
    rate = imu_info.get('rate_hz', 400)
    print(f"  Sample rate: ~{rate:.0f} Hz")
    print(f"  Accel mean:  {imu_info.get('accel_mean', 'N/A')}")
    print(f"  Gyro bias:   {imu_info.get('gyro_mean', 'N/A')}")
    print(f"  Accel noise: {imu_info.get('accel_noise_density', 'N/A')} m/s²/√Hz")
    print(f"  Gyro noise:  {imu_info.get('gyro_noise_density', 'N/A')} rad/s/√Hz")

    if gyr_static is not None and len(gyr_static) > 100:
        print(f"\n  Allan variance analysis (gyroscope):")
        for axis, name in enumerate(['X', 'Y', 'Z']):
            taus, avars = allan_variance_1d(gyr_static[:, axis], rate)
            if len(taus) > 0:
                adevs = np.sqrt(avars)
                min_idx = np.argmin(adevs)
                print(f"    {name}: min ADEV = {adevs[min_idx]:.6f} rad/s @ tau={taus[min_idx]:.2f}s")
                tau1_idx = np.argmin(np.abs(taus - 1.0))
                if tau1_idx < len(adevs):
                    print(f"       ADEV @ 1s = {adevs[tau1_idx]:.6f} rad/s (bias instability proxy)")

    sep("UNDISTORTION VERDICT")
    verdict = report.get('undist_verdict', 'unknown')
    print(f"  Verdict: {verdict.upper()}")

    rot_noud = report.get('rotation_noundist', [])
    rot_ud = report.get('rotation_undist', [])
    ok_noud = sum(1 for r in rot_noud if r['success'])
    ok_ud = sum(1 for r in rot_ud if r['success'])
    n = max(len(rot_noud), 1)

    print(f"  Without undistort: {ok_noud}/{n} success ({100 * ok_noud / n:.0f}%)")
    print(f"  With undistort   : {ok_ud}/{n} success ({100 * ok_ud / n:.0f}%)")

    if ok_noud > 0:
        rmse_noud = np.mean([r['rmse'] for r in rot_noud if r['success']])
        inl_noud = np.mean([r['n_inliers'] for r in rot_noud if r['success']])
        print(f"  Without: RMSE={rmse_noud:.2f}, inliers={inl_noud:.0f}")
    if ok_ud > 0:
        rmse_ud = np.mean([r['rmse'] for r in rot_ud if r['success']])
        inl_ud = np.mean([r['n_inliers'] for r in rot_ud if r['success']])
        print(f"  With:    RMSE={rmse_ud:.2f}, inliers={inl_ud:.0f}")

    sep("T_IC (IMU-CAMERA EXTRINSIC) ESTIMATION")
    T_IC = estimate_tic_from_rotation(report, imu_rot)

    sep("RECOMMENDED PARAMETERS")

    gyr_std = np.array(imu_info.get('gyro_std', [0.001, 0.001, 0.001]))
    acc_std = np.array(imu_info.get('accel_std', [0.01, 0.01, 0.01]))
    sg = float(np.mean(gyr_std))
    sa = float(np.mean(acc_std))

    print(f"\n  For StateEstimator:")
    print(f"    sigma_gyro  = {sg:.6f}")
    print(f"    sigma_accel = {sa:.6f}")
    print(f"    sigma_bg    = {sg * 0.01:.8f}")
    print(f"    sigma_ba    = {sa * 0.01:.8f}")

    if T_IC is not None:
        print(f"\n  T_IC matrix (copy-paste into code):")
        print(f"    T_IC = np.array([")
        for row in T_IC if isinstance(T_IC, np.ndarray) else np.eye(4):
            print(f"        [{row[0]:+.8f}, {row[1]:+.8f}, {row[2]:+.8f}, {row[3]:+.8f}],")
        print(f"    ])")

    if verdict == "disable":
        print(f"\n  For VisualOdometry:")
        print(f"    Pass dist_coeffs=None (or np.zeros(5))")
        print(f"    Do NOT pass vo_image_size")
        print(f"    This disables undistortion which hurts tracking with this camera.")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
