import csv
import time

import cv2
import numpy as np

from camera_thread import GeminiThread
from depth_processor import DepthProcessor
from visual_odometry import VisualOdometry

CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30
RUN_SECONDS = 45.0
WARMUP_SECONDS = 1.0
MIN_VALID_DEPTH_FRAC = 0.1
VO_UPDATE_CONF = 0.25
PRINT_EVERY_FRAMES = 1
CSV_PATH = "still_camera_drift_log.csv"


def rotation_angle_deg(R):
    cos_a = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def pose_error_to_start(T_start, T_now):
    dR = T_start[:3, :3].T @ T_now[:3, :3]
    dt = T_now[:3, 3] - T_start[:3, 3]
    return float(np.linalg.norm(dt)), rotation_angle_deg(dR)


def main():
    cam = GeminiThread()
    rows = []

    try:
        print("Starting camera...")
        cam.start()
        time.sleep(WARMUP_SECONDS)

        calib = cam.get_calibration()
        ci = calib.color_intrinsic
        K = np.array([[ci.fx, 0.0, ci.cx], [0.0, ci.fy, ci.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        depth_proc = DepthProcessor()
        vo = VisualOdometry(K)

        print("Running still-camera diagnostic...")
        print("Expected result: near-zero per-frame motion and near-constant global pose.\n")

        last_cam_t = 0
        frame_count = 0
        accepted_vo = 0
        vo_fail = 0
        low_conf = 0
        depth_skip = 0

        T_vo_world = np.eye(4, dtype=np.float64)
        T_vo_start = None

        start_run = time.monotonic()
        while time.monotonic() - start_run < RUN_SECONDS:
            sample = cam.pop_next_rgbd()
            if sample is None:
                time.sleep(0.002)
                continue

            if sample.t_us <= last_cam_t:
                time.sleep(0.001)
                continue

            last_cam_t = sample.t_us
            t_cam = float(sample.t_us * 1e-6)
            frame_count += 1

            depth_m, _, _ = depth_proc.process(sample.depth_u16, sample.depth_scale)
            valid_frac = float((depth_m > 0).mean())
            if valid_frac < MIN_VALID_DEPTH_FRAC:
                depth_skip += 1
                continue

            gray = cv2.cvtColor(sample.color_bgr, cv2.COLOR_BGR2GRAY)
            vo_result = vo.compute(gray, depth_m)
            success = vo_result.success
            Rt = vo_result.T_WC
            conf = vo_result.confidence

            rt_t = float(np.linalg.norm(Rt[:3, 3])) if success else np.nan
            rt_r = rotation_angle_deg(Rt[:3, :3]) if success else np.nan

            if success and conf > VO_UPDATE_CONF:
                accepted_vo += 1
                T_vo_world = T_vo_world @ np.linalg.inv(Rt)
            else:
                if not success:
                    vo_fail += 1
                else:
                    low_conf += 1

            if T_vo_start is None:
                T_vo_start = T_vo_world.copy()

            vo_drift_t, vo_drift_r = pose_error_to_start(T_vo_start, T_vo_world)

            row = {
                "frame": frame_count,
                "t_cam": t_cam,
                "valid_frac": valid_frac,
                "vo_success": int(success),
                "vo_conf": float(conf),
                "vo_rt_t_m": rt_t,
                "vo_rt_r_deg": rt_r,
                "vo_global_drift_t_m": vo_drift_t,
                "vo_global_drift_r_deg": vo_drift_r,
            }
            rows.append(row)

            if frame_count % PRINT_EVERY_FRAMES == 0:
                print(
                    f"[{frame_count:5d}] "
                    f"depth={valid_frac:0.2f} "
                    f"vo_ok={int(success)} conf={conf:0.2f} "
                    f"vo_dt={0.0 if np.isnan(rt_t) else rt_t:0.4f}m "
                    f"vo_dr={0.0 if np.isnan(rt_r) else rt_r:0.3f}deg "
                    f"drift_vo={vo_drift_t:0.4f}m/{vo_drift_r:0.3f}deg"
                )

        if rows:
            with open(CSV_PATH, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            vo_steps_t = [r["vo_rt_t_m"] for r in rows if not np.isnan(r["vo_rt_t_m"])]
            vo_steps_r = [r["vo_rt_r_deg"] for r in rows if not np.isnan(r["vo_rt_r_deg"])]
            vo_drift_t = [r["vo_global_drift_t_m"] for r in rows]
            vo_drift_r = [r["vo_global_drift_r_deg"] for r in rows]

            print("\n=== Still Camera Diagnostic Summary ===")
            print(f"Frames processed: {frame_count}")
            print(f"Rows logged: {len(rows)}")
            print(f"Depth skipped (<{MIN_VALID_DEPTH_FRAC:.2f} valid): {depth_skip}")
            print(f"VO accepted (conf>{VO_UPDATE_CONF:.2f}): {accepted_vo}")
            print(f"VO failed: {vo_fail}")
            print(f"VO low confidence: {low_conf}")
            if vo_steps_t:
                print(
                    f"VO per-frame translation | mean={np.mean(vo_steps_t):.6f}m "
                    f"p95={np.percentile(vo_steps_t, 95):.6f}m max={np.max(vo_steps_t):.6f}m"
                )
                print(
                    f"VO per-frame rotation    | mean={np.mean(vo_steps_r):.4f}deg "
                    f"p95={np.percentile(vo_steps_r, 95):.4f}deg max={np.max(vo_steps_r):.4f}deg"
                )
            print(
                f"VO global drift end       | t={vo_drift_t[-1]:.6f}m r={vo_drift_r[-1]:.4f}deg "
                f"(max t={np.max(vo_drift_t):.6f}m, max r={np.max(vo_drift_r):.4f}deg)"
            )
            print(f"CSV log saved to: {CSV_PATH}")
        else:
            print("No valid frames were logged.")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cam.stop()


if __name__ == "__main__":
    main()
