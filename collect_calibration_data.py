import json
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from depth_processor import DepthProcessor
from camera_thread import RealSenseThread
from visual_odometry import VisualOdometry

CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30

WARMUP_SECONDS = 3.0
DEPTH_TEMPORAL_FRAMES = 30
POST_STILL_SECONDS = 2.0

current_date = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_PATH = f"vo_diagnostic_{current_date}.json"

TESTS = [
    {
        "name": "static",
        "type": "static",
        "duration_s": 10.0,
        "instruction": "Keep camera PERFECTLY STILL",
    },
    {
        "name": "yaw_left",
        "type": "rotation",
        "instruction": "Rotate ~90° LEFT then return to start",
    },
    {
        "name": "yaw_right",
        "type": "rotation",
        "instruction": "Rotate ~90° RIGHT then return to start",
    },
    {
        "name": "pitch_up",
        "type": "rotation",
        "instruction": "Tilt ~90° UP then return to start",
    },
    {
        "name": "pitch_down",
        "type": "rotation",
        "instruction": "Tilt ~90° DOWN then return to start",
    },
    {
        "name": "roll_cw",
        "type": "rotation",
        "instruction": "Roll ~90° CLOCKWISE then return to start",
    },
    {
        "name": "roll_ccw",
        "type": "rotation",
        "instruction": "Roll ~90° COUNTER-CLOCKWISE then return to start",
    },
    {
        "name": "translate_left",
        "type": "translation",
        "instruction": "Move ~10cm LEFT then return to start",
    },
    {
        "name": "translate_right",
        "type": "translation",
        "instruction": "Move ~10cm RIGHT then return to start",
    },
    {
        "name": "translate_up",
        "type": "translation",
        "instruction": "Move ~10cm UP then return to start",
    },
    {
        "name": "translate_down",
        "type": "translation",
        "instruction": "Move ~10cm DOWN then return to start",
    },
    {
        "name": "translate_forward",
        "type": "translation",
        "instruction": "Move ~10cm FORWARD then return to start",
    },
    {
        "name": "translate_backward",
        "type": "translation",
        "instruction": "Move ~10cm BACKWARD then return to start",
    },
]

ROTATION_PAIRS = [
    ("yaw_left",    "yaw_right",         "Yaw L/R"),
    ("pitch_up",    "pitch_down",        "Pitch U/D"),
    ("roll_cw",     "roll_ccw",          "Roll CW/CCW"),
]

TRANSLATION_PAIRS = [
    ("translate_left",    "translate_right",    "Left/Right"),
    ("translate_up",      "translate_down",     "Up/Down"),
    ("translate_forward", "translate_backward", "Fwd/Back"),
]


def features_and_flow(prev_gray, curr_gray):
    pts_curr = cv2.goodFeaturesToTrack(
        curr_gray, maxCorners=400, qualityLevel=0.01, minDistance=12, blockSize=7
    )
    n_feat = len(pts_curr) if pts_curr is not None else 0
    if prev_gray is None or n_feat < 10:
        return n_feat, 0, 0.0
    pts_prev = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=400, qualityLevel=0.01, minDistance=12, blockSize=7
    )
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


def record_frame(t_cam, vo_ok, confidence, Rt, T_WC, depth_m, prev_gray, gray):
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
    last_cam_t = 0.0
    prev_gray = None
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        s = cam.get_latest()
        if s is not None and s[0] > last_cam_t:
            t_cam, color, depth_raw = s
            last_cam_t = t_cam
            depth_m = depth_proc.process(depth_raw)
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            vo.compute(gray, depth_m, None)
            prev_gray = gray
        time.sleep(0.005)
    return vo, prev_gray, last_cam_t


def run_static_test(test, cam, depth_proc, K):
    print(f"\n{'=' * 60}")
    print(f"  Test: {test['name']}  [static]")
    print(f"  >> {test['instruction']}")
    print(f"{'=' * 60}")
    input("  Press Enter when ready to begin...")

    print(f"  Warming up VO ({WARMUP_SECONDS:.0f}s)...")
    vo, prev_gray, last_cam_t = warmup_vo(cam, depth_proc, K, WARMUP_SECONDS)

    T_WC = np.eye(4)
    prev_Rt = None
    fail_streak = 0
    frames = []
    depth_buf = []
    duration_s = test["duration_s"]

    print(f"  Recording {duration_s:.0f}s — stay STILL!")
    t0 = time.monotonic()

    while time.monotonic() - t0 < duration_s:
        s = cam.get_latest()
        if s is None or s[0] <= last_cam_t:
            time.sleep(0.003)
            continue

        t_cam, color, depth_raw = s
        last_cam_t = t_cam
        depth_m = depth_proc.process(depth_raw)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

        init_rt = None
        if prev_Rt is not None and np.linalg.norm(prev_Rt[:3, 3]) < 0.5:
            init_rt = prev_Rt

        success, Rt, confidence = vo.compute(gray, depth_m, init_rt)

        if success and confidence > 0.15:
            T_WC = T_WC @ np.linalg.inv(Rt)
            fail_streak = 0
            prev_Rt = Rt.copy()
        else:
            fail_streak += 1
            if fail_streak >= 5:
                vo.reset()
                fail_streak = 0

        frame = record_frame(t_cam, success, confidence, Rt, T_WC, depth_m, prev_gray, gray)
        frames.append(frame)
        prev_gray = gray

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
    vo_warm, prev_gray, last_cam_t = warmup_vo(cam, depth_proc, K, WARMUP_SECONDS)

    input("  Press Enter to START recording...")
    print("  Recording... Press Enter when done.")

    stop_flag = threading.Event()

    def wait_for_stop():
        input()
        stop_flag.set()

    stop_thread = threading.Thread(target=wait_for_stop, daemon=True)
    stop_thread.start()

    vo = VisualOdometry(K)
    T_WC = np.eye(4)
    prev_Rt = None
    fail_streak = 0
    frames = []
    t0 = time.monotonic()

    while not stop_flag.is_set():
        s = cam.get_latest()
        if s is None or s[0] <= last_cam_t:
            time.sleep(0.003)
            continue

        t_cam, color, depth_raw = s
        last_cam_t = t_cam
        depth_m = depth_proc.process(depth_raw)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

        init_rt = None
        if prev_Rt is not None and np.linalg.norm(prev_Rt[:3, 3]) < 0.5:
            init_rt = prev_Rt

        success, Rt, confidence = vo.compute(gray, depth_m, init_rt)

        if success and confidence > 0.15:
            T_WC = T_WC @ np.linalg.inv(Rt)
            fail_streak = 0
            prev_Rt = Rt.copy()
        else:
            fail_streak += 1
            if fail_streak >= 5:
                vo.reset()
                fail_streak = 0

        frame = record_frame(t_cam, success, confidence, Rt, T_WC, depth_m, prev_gray, gray)
        frames.append(frame)
        prev_gray = gray

        if len(frames) % 15 == 0:
            elapsed = time.monotonic() - t0
            p = frame["pos"]
            e = frame["euler"]
            print(
                f"    [{elapsed:4.1f}s] pos=[{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}] "
                f"euler=[{e[0]:+5.1f} {e[1]:+5.1f} {e[2]:+5.1f}] conf={frame['conf']:.2f}"
            )

    motion_end_idx = len(frames)
    print(f"  Recording {POST_STILL_SECONDS:.0f}s post-still...")
    t_post = time.monotonic()
    while time.monotonic() - t_post < POST_STILL_SECONDS:
        s = cam.get_latest()
        if s is None or s[0] <= last_cam_t:
            time.sleep(0.003)
            continue
        t_cam, color, depth_raw = s
        last_cam_t = t_cam
        depth_m = depth_proc.process(depth_raw)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

        init_rt = None
        if prev_Rt is not None and np.linalg.norm(prev_Rt[:3, 3]) < 0.5:
            init_rt = prev_Rt

        success, Rt, confidence = vo.compute(gray, depth_m, init_rt)
        if success and confidence > 0.15:
            T_WC = T_WC @ np.linalg.inv(Rt)
            prev_Rt = Rt.copy()

        frame = record_frame(t_cam, success, confidence, Rt, T_WC, depth_m, prev_gray, gray)
        frames.append(frame)
        prev_gray = gray

    n_ok = sum(1 for f in frames if f["vo_ok"])
    avg_conf = float(np.mean([f["conf"] for f in frames])) if frames else 0.0
    print(f"\n  Summary: {len(frames)} frames  VO={100 * n_ok / max(1, len(frames)):.1f}%  conf={avg_conf:.3f}")
    if frames:
        final_pos = np.array(frames[-1]["pos"])
        peak_pos = max(np.linalg.norm(f["pos"]) for f in frames)
        eulers = np.array([f["euler"] for f in frames])
        euler_range = eulers.max(axis=0) - eulers.min(axis=0)
        print(
            f"  Peak |pos|: {peak_pos * 100:.1f}cm  "
            f"Final: [{final_pos[0]:+.3f} {final_pos[1]:+.3f} {final_pos[2]:+.3f}]m"
        )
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
    cam = RealSenseThread(width=CAM_WIDTH, height=CAM_HEIGHT, fps=CAM_FPS)

    print("Starting camera...")
    cam.start()
    time.sleep(0.5)

    intr = cam.color_intrinsics
    K = np.array(
        [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    depth_proc = DepthProcessor(depth_scale=cam.depth_scale)

    vo_ref = VisualOdometry(K)
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "camera": {
            "width": CAM_WIDTH,
            "height": CAM_HEIGHT,
            "fps": CAM_FPS,
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "cx": float(intr.ppx),
            "cy": float(intr.ppy),
            "depth_scale": float(cam.depth_scale),
        },
        "vo_params": {
            "min_depth": vo_ref.min_depth,
            "max_depth": vo_ref.max_depth,
            "max_depth_diff": vo_ref.max_depth_diff,
            "iter_counts": vo_ref.iter_counts,
            "min_gradient_magnitudes": vo_ref.min_gradient_magnitudes,
            "max_points_part": vo_ref.max_points_part,
            "max_step_translation": vo_ref.max_step_translation,
            "max_step_rotation_deg": float(np.degrees(vo_ref.max_step_rotation)),
            "keyframe_max_frames": vo_ref._kf_max_frames,
            "keyframe_translation_thr": vo_ref._kf_translation_thr,
            "keyframe_rotation_deg_thr": float(np.degrees(vo_ref._kf_rotation_thr)),
            "confidence_threshold": 0.15,
            "fail_streak_reset": 5,
        },
        "depth_proc": {
            "filter": "median_ksize5_uint16",
            "min_depth": float(depth_proc.min_depth),
            "max_depth": float(depth_proc.max_depth),
        },
        "rs_filters": {
            "spatial": {"magnitude": 2, "smooth_alpha": 0.5, "smooth_delta": 20},
            "temporal": {"smooth_alpha": 0.8, "smooth_delta": 20},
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
