import json
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from depth_processor import DepthProcessor
from camera_thread import GeminiThread
from visual_odometry import VisualOdometry

CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30

WARMUP_SECONDS = 3.0
DEPTH_TEMPORAL_FRAMES = 30
POST_STILL_SECONDS = 2.0
CONF_THRESHOLD = 0.3

current_date = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_PATH = f"vo_diagnostic_{current_date}.json"

TESTS = [
    {"name": "static", "type": "static", "duration_s": 10.0, "instruction": "Keep camera PERFECTLY STILL"},
    {"name": "yaw_left", "type": "rotation", "instruction": "Rotate ~90° LEFT then return to start"},
    {"name": "yaw_right", "type": "rotation", "instruction": "Rotate ~90° RIGHT then return to start"},
    {"name": "pitch_up", "type": "rotation", "instruction": "Tilt ~90° UP then return to start"},
    {"name": "pitch_down", "type": "rotation", "instruction": "Tilt ~90° DOWN then return to start"},
    {"name": "roll_cw", "type": "rotation", "instruction": "Roll ~90° CLOCKWISE then return to start"},
    {"name": "roll_ccw", "type": "rotation", "instruction": "Roll ~90° COUNTER-CLOCKWISE then return to start"},
    {"name": "translate_left", "type": "translation", "instruction": "Move ~10cm LEFT then return to start"},
    {"name": "translate_right", "type": "translation", "instruction": "Move ~10cm RIGHT then return to start"},
    {"name": "translate_up", "type": "translation", "instruction": "Move ~10cm UP then return to start"},
    {"name": "translate_down", "type": "translation", "instruction": "Move ~10cm DOWN then return to start"},
    {"name": "translate_forward", "type": "translation", "instruction": "Move ~10cm FORWARD then return to start"},
    {"name": "translate_backward", "type": "translation", "instruction": "Move ~10cm BACKWARD then return to start"},
]

ROTATION_PAIRS = [
    ("yaw_left", "yaw_right", "Yaw L/R"),
    ("pitch_up", "pitch_down", "Pitch U/D"),
    ("roll_cw", "roll_ccw", "Roll CW/CCW"),
]

TRANSLATION_PAIRS = [
    ("translate_left", "translate_right", "Left/Right"),
    ("translate_up", "translate_down", "Up/Down"),
    ("translate_forward", "translate_backward", "Fwd/Back"),
]


def features_and_flow(prev_gray, curr_gray):
    pts_curr = cv2.goodFeaturesToTrack(curr_gray, maxCorners=400, qualityLevel=0.01, minDistance=12, blockSize=7)
    n_feat = len(pts_curr) if pts_curr is not None else 0
    if prev_gray is None or n_feat < 10:
        return n_feat, 0, 0.0
    pts_prev = cv2.goodFeaturesToTrack(prev_gray, maxCorners=400, qualityLevel=0.01, minDistance=12, blockSize=7)
    if pts_prev is None or len(pts_prev) < 10:
        return n_feat, 0, 0.0
    pts_next, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts_prev, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if status is None:
        return n_feat, 0, 0.0
    good = status.ravel() == 1
    tracked = int(good.sum())
    if tracked < 5:
        return n_feat, tracked, 0.0
    dxy = pts_next[good].reshape(-1, 2) - pts_prev[good].reshape(-1, 2)
    return n_feat, tracked, float(np.median(np.linalg.norm(dxy, axis=1)))


def record_frame(t_cam, vo_ok, confidence, T_WC_prev, T_WC, depth_m, prev_gray, gray):
    Rt = np.linalg.inv(T_WC_prev) @ T_WC
    step_t = Rt[:3, 3].tolist()
    step_t_norm = float(np.linalg.norm(Rt[:3, 3]))
    cos_a = float(np.clip((np.trace(Rt[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))
    step_r_deg = float(np.degrees(np.arccos(cos_a)))
    step_r_euler = Rotation.from_matrix(Rt[:3, :3]).as_euler("xyz", degrees=True).tolist()

    pos = T_WC[:3, 3].tolist()
    euler = Rotation.from_matrix(T_WC[:3, :3]).as_euler("xyz", degrees=True).tolist()

    valid = depth_m > 0
    d_frac = float(valid.mean())
    d = depth_m[valid]
    d_mean = float(d.mean()) if len(d) > 100 else 0.0
    d_std = float(d.std()) if len(d) > 100 else 0.0

    n_feat, tracked, flow = features_and_flow(prev_gray, gray)

    return {
        "t": float(t_cam),
        "vo_ok": bool(vo_ok),
        "conf": round(float(confidence), 4),
        "step_t": [round(v, 6) for v in step_t],
        "step_t_norm": round(step_t_norm, 6),
        "step_r_deg": round(step_r_deg, 3),
        "step_r_euler": [round(v, 3) for v in step_r_euler],
        "pos": [round(v, 6) for v in pos],
        "euler": [round(v, 3) for v in euler],
        "d_frac": round(d_frac, 4),
        "d_mean": round(d_mean, 4),
        "d_std": round(d_std, 4),
        "feat": n_feat,
        "tracked": tracked,
        "flow": round(flow, 2),
    }


def compute_depth_temporal_noise(buf):
    if len(buf) < 10:
        return {}
    stack = np.stack(buf, axis=0)
    all_valid = np.all(stack > 0, axis=0)
    n_valid = int(all_valid.sum())
    if n_valid < 100:
        return {"n_frames": len(buf), "n_always_valid": n_valid}
    pix_std = stack[:, all_valid].std(axis=0)
    return {
        "n_frames": len(buf),
        "n_always_valid": n_valid,
        "std_mean_mm": round(float(pix_std.mean() * 1000), 3),
        "std_median_mm": round(float(np.median(pix_std) * 1000), 3),
        "std_p95_mm": round(float(np.percentile(pix_std, 95) * 1000), 3),
        "std_max_mm": round(float(pix_std.max() * 1000), 3),
        "pct_gt_5mm": round(float((pix_std > 0.005).mean() * 100), 2),
        "pct_gt_10mm": round(float((pix_std > 0.010).mean() * 100), 2),
    }


def warmup_vo(cam, depth_proc, K, seconds):
    vo = VisualOdometry(K)
    last_cam_t = 0
    prev_gray = None
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        s = cam.pop_next_rgbd()
        if s is not None and s.t_us > last_cam_t:
            last_cam_t = s.t_us
            depth_m, _, _ = depth_proc.process(s.depth_u16, s.depth_scale)
            gray = cv2.cvtColor(s.color_bgr, cv2.COLOR_BGR2GRAY)
            vo.compute(gray, depth_m)
            prev_gray = gray
        else:
            time.sleep(0.005)
    return prev_gray, last_cam_t


def _vo_loop(cam, depth_proc, K, last_cam_t, prev_gray, stop_fn):
    vo = VisualOdometry(K)
    T_WC_prev = np.eye(4)
    frames = []

    while not stop_fn():
        s = cam.pop_next_rgbd()
        if s is None or s.t_us <= last_cam_t:
            time.sleep(0.003)
            continue

        last_cam_t = s.t_us
        depth_m, _, _ = depth_proc.process(s.depth_u16, s.depth_scale)
        gray = cv2.cvtColor(s.color_bgr, cv2.COLOR_BGR2GRAY)

        vo_result = vo.compute(gray, depth_m)
        success = vo_result.success
        T_WC = vo_result.T_WC
        confidence = vo_result.confidence

        T_WC_used = T_WC if success and confidence > CONF_THRESHOLD else T_WC_prev
        t_cam = float(s.t_us * 1e-6)
        frame = record_frame(t_cam, success, confidence, T_WC_prev, T_WC_used, depth_m, prev_gray, gray)
        frames.append(frame)
        prev_gray = gray
        if success and confidence > CONF_THRESHOLD:
            T_WC_prev = T_WC.copy()

        if len(frames) % 15 == 0:
            p = frame["pos"]
            e = frame["euler"]
            print(
                f"    pos=[{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}] "
                f"euler=[{e[0]:+5.1f} {e[1]:+5.1f} {e[2]:+5.1f}] conf={frame['conf']:.2f}"
            )

    return vo, frames, T_WC_prev, prev_gray, last_cam_t


def run_static_test(test, cam, depth_proc, K):
    print(f"\n{'=' * 60}")
    print(f"  Test: {test['name']}  [static]")
    print(f"  >> {test['instruction']}")
    print(f"{'=' * 60}")
    input("  Press Enter when ready to begin...")

    print(f"  Warming up VO ({WARMUP_SECONDS:.0f}s)...")
    prev_gray, last_cam_t = warmup_vo(cam, depth_proc, K, WARMUP_SECONDS)

    vo = VisualOdometry(K)
    T_WC_prev = np.eye(4)
    frames = []
    depth_buf = []
    duration_s = test["duration_s"]

    print(f"  Recording {duration_s:.0f}s — stay STILL!")
    t0 = time.monotonic()

    while time.monotonic() - t0 < duration_s:
        s = cam.pop_next_rgbd()
        if s is None or s.t_us <= last_cam_t:
            time.sleep(0.003)
            continue

        last_cam_t = s.t_us
        depth_m, _, _ = depth_proc.process(s.depth_u16, s.depth_scale)
        gray = cv2.cvtColor(s.color_bgr, cv2.COLOR_BGR2GRAY)

        vo_result = vo.compute(gray, depth_m)
        success = vo_result.success
        T_WC = vo_result.T_WC
        confidence = vo_result.confidence

        T_WC_used = T_WC if success and confidence > CONF_THRESHOLD else T_WC_prev
        t_cam = float(s.t_us * 1e-6)
        frame = record_frame(t_cam, success, confidence, T_WC_prev, T_WC_used, depth_m, prev_gray, gray)
        frames.append(frame)
        prev_gray = gray
        if success and confidence > CONF_THRESHOLD:
            T_WC_prev = T_WC.copy()

        depth_buf.append(depth_m.copy())
        if len(depth_buf) > DEPTH_TEMPORAL_FRAMES:
            depth_buf.pop(0)

        if len(frames) % 20 == 0:
            p = frame["pos"]
            remaining = duration_s - (time.monotonic() - t0)
            print(f"    [{remaining:4.1f}s] pos=[{p[0]:+.4f} {p[1]:+.4f} {p[2]:+.4f}] conf={frame['conf']:.2f}")

    n_ok = sum(1 for f in frames if f["vo_ok"])
    avg_conf = float(np.mean([f["conf"] for f in frames])) if frames else 0.0
    print(f"\n  Summary: {len(frames)} frames  VO={100 * n_ok / max(1, len(frames)):.1f}%  conf={avg_conf:.3f}")

    return {
        "name": test["name"],
        "type": "static",
        "duration_s": round(time.monotonic() - t0, 2),
        "n_frames": len(frames),
        "frames": frames,
        "depth_temporal_noise": compute_depth_temporal_noise(depth_buf),
    }


def run_motion_test(test, cam, depth_proc, K):
    print(f"\n{'=' * 60}")
    print(f"  Test: {test['name']}  [{test['type']}]")
    print(f"  >> {test['instruction']}")
    print(f"{'=' * 60}")
    input("  Press Enter when ready...")

    print(f"  Warming up VO ({WARMUP_SECONDS:.0f}s)...")
    prev_gray, last_cam_t = warmup_vo(cam, depth_proc, K, WARMUP_SECONDS)

    input("  Press Enter to START recording...")
    print("  Recording... Press Enter when done.")

    stop_flag = threading.Event()
    threading.Thread(target=lambda: (input(), stop_flag.set()), daemon=True).start()

    t0 = time.monotonic()
    vo, frames, T_WC_prev, prev_gray, last_cam_t = _vo_loop(cam, depth_proc, K, last_cam_t, prev_gray, stop_flag.is_set)

    motion_end_idx = len(frames)
    print(f"  Recording {POST_STILL_SECONDS:.0f}s post-still...")
    t_post = time.monotonic()
    while time.monotonic() - t_post < POST_STILL_SECONDS:
        s = cam.pop_next_rgbd()
        if s is None or s.t_us <= last_cam_t:
            time.sleep(0.003)
            continue
        last_cam_t = s.t_us
        depth_m, _, _ = depth_proc.process(s.depth_u16, s.depth_scale)
        gray = cv2.cvtColor(s.color_bgr, cv2.COLOR_BGR2GRAY)

        vo_result = vo.compute(gray, depth_m)
        success = vo_result.success
        T_WC = vo_result.T_WC
        confidence = vo_result.confidence

        T_WC_used = T_WC if success and confidence > CONF_THRESHOLD else T_WC_prev
        t_cam = float(s.t_us * 1e-6)
        frame = record_frame(t_cam, success, confidence, T_WC_prev, T_WC_used, depth_m, prev_gray, gray)
        frames.append(frame)
        prev_gray = gray
        if success and confidence > CONF_THRESHOLD:
            T_WC_prev = T_WC.copy()

    n_ok = sum(1 for f in frames if f["vo_ok"])
    avg_conf = float(np.mean([f["conf"] for f in frames])) if frames else 0.0
    print(f"\n  Summary: {len(frames)} frames  VO={100 * n_ok / max(1, len(frames)):.1f}%  conf={avg_conf:.3f}")
    if frames:
        final_pos = np.array(frames[-1]["pos"])
        peak_pos = max(np.linalg.norm(f["pos"]) for f in frames)
        eulers = np.array([f["euler"] for f in frames])
        euler_range = eulers.max(axis=0) - eulers.min(axis=0)
        print(f"  Peak |pos|: {peak_pos * 100:.1f}cm  Final: [{final_pos[0]:+.3f} {final_pos[1]:+.3f} {final_pos[2]:+.3f}]m")
        print(f"  Euler range: [{euler_range[0]:.1f}° {euler_range[1]:.1f}° {euler_range[2]:.1f}°]")

    return {
        "name": test["name"],
        "type": test["type"],
        "duration_s": round(time.monotonic() - t0, 2),
        "n_frames": len(frames),
        "motion_end_idx": motion_end_idx,
        "frames": frames,
    }


def main():
    cam = GeminiThread()
    print("Starting camera...")
    cam.start()
    time.sleep(1.0)

    calib = cam.get_calibration()
    ci = calib.color_intrinsic
    K = np.array([[ci.fx, 0.0, ci.cx], [0.0, ci.fy, ci.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth_proc = DepthProcessor()

    vo_ref = VisualOdometry(K)
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "camera": {
            "width": calib.color_width, "height": calib.color_height,
            "fx": float(ci.fx), "fy": float(ci.fy),
            "cx": float(ci.cx), "cy": float(ci.cy),
            "depth_scale": float(calib.depth_scale),
        },
        "vo_params": {
            "method": "lk_pnp_ransac_vio",
            "min_depth": vo_ref.min_depth,
            "max_depth": vo_ref.max_depth,
            "max_features": vo_ref.max_features,
            "min_inliers": vo_ref.min_inliers,
            "kf_min_tracked": vo_ref.kf_min_tracked,
            "kf_max_frames": vo_ref.kf_max_frames,
            "kf_max_translation": vo_ref.kf_max_translation,
            "kf_max_rotation_deg": float(np.degrees(vo_ref.kf_max_rotation)),
            "reprojection_error": vo_ref.reprojection_error,
            "ransac_iters": vo_ref.ransac_iters,
            "confidence_threshold": CONF_THRESHOLD,
        },
        "depth_proc": {
            "filter": "orbbec_recommended",
            "min_depth": float(depth_proc.min_depth_m),
            "max_depth": float(depth_proc.max_depth_m),
        },
        "rotation_pairs": ROTATION_PAIRS,
        "translation_pairs": TRANSLATION_PAIRS,
    }
    del vo_ref

    all_tests = []
    for test in TESTS:
        if test["type"] == "static":
            result = run_static_test(test, cam, depth_proc, K)
        else:
            result = run_motion_test(test, cam, depth_proc, K)
        all_tests.append(result)

    def json_default(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    output = {"metadata": metadata, "tests": all_tests}
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=1, default=json_default)

    print(f"\n{'=' * 60}")
    print(f"  Saved: {OUTPUT_PATH}")
    print(f"{'=' * 60}")

    cam.stop()
    print("Done.")


if __name__ == "__main__":
    main()
