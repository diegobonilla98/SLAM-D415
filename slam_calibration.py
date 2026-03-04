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
WARMUP_S = 3.0
CONF_THRESHOLD = 0.15
FAIL_STREAK_RESET = 5
EXPLOSION_SIGMA = 4.0
EXPLOSION_FLOOR_MM = 8.0
CONTEXT_WINDOW = 4

OUTPUT_PATH = f"slam_diag_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

TESTS = [
    {
        "id": "static",
        "label": "Static Baseline",
        "type": "static",
        "duration_s": 15.0,
        "instruction": "Place camera on stable surface. DO NOT TOUCH for 15 seconds.",
    },
    {
        "id": "yaw_360",
        "label": "360° Yaw (no translation)",
        "type": "rotation_loop",
        "instruction": "Slowly spin camera a FULL 360° around vertical axis. NO translation. One complete horizontal circle.",
    },
    {
        "id": "circle_fb",
        "label": "Forward/Back Vertical Circle",
        "type": "translation_loop",
        "instruction": "Trace a vertical circle: FORWARD ~40cm → DOWN ~40cm → BACKWARD ~40cm → UP back to start. Camera faces FORWARD throughout, NO rotation.",
    },
    {
        "id": "circle_ud",
        "label": "Up/Down Vertical Circle",
        "type": "translation_loop",
        "instruction": "Trace a vertical circle: UP ~40cm → FORWARD ~40cm → DOWN ~40cm → BACKWARD to start. Camera faces FORWARD throughout, NO rotation.",
    },
    {
        "id": "translate_straight",
        "label": "Straight Translation (scale test)",
        "type": "translation_scale",
        "instruction": "Move camera STRAIGHT forward as far as possible (aim for 5m). Keep perfectly level, NO rotation. Press Enter when done. Measure actual distance.",
    },
]

AXIS_LABELS = ["X(left)", "Y(up)", "Z(fwd)"]


def features_and_flow(prev_gray, curr_gray):
    pts = cv2.goodFeaturesToTrack(curr_gray, maxCorners=400, qualityLevel=0.01, minDistance=12, blockSize=7)
    n_feat = len(pts) if pts is not None else 0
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


def make_frame_record(t_cam, vo_ok, confidence, Rt, T_WC, depth_m, prev_gray, gray, fps, fail_streak, kf_event):
    step_t = Rt[:3, 3]
    cos_a = np.clip((np.trace(Rt[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    valid = depth_m > 0
    d = depth_m[valid]
    n_feat, tracked, flow = features_and_flow(prev_gray, gray)
    return {
        "t": round(float(t_cam), 4),
        "vo_ok": bool(vo_ok),
        "conf": round(float(confidence), 4),
        "step_t": [round(float(v), 6) for v in step_t.tolist()],
        "step_t_norm": round(float(np.linalg.norm(step_t)), 6),
        "step_r_deg": round(float(np.degrees(np.arccos(cos_a))), 3),
        "step_r_euler": [round(v, 3) for v in Rotation.from_matrix(Rt[:3, :3]).as_euler("xyz", degrees=True).tolist()],
        "pos": [round(float(v), 6) for v in T_WC[:3, 3].tolist()],
        "euler": [round(v, 3) for v in Rotation.from_matrix(T_WC[:3, :3]).as_euler("xyz", degrees=True).tolist()],
        "d_frac": round(float(valid.mean()), 4),
        "d_mean": round(float(d.mean()) if len(d) > 100 else 0.0, 4),
        "d_std": round(float(d.std()) if len(d) > 100 else 0.0, 4),
        "feat": n_feat,
        "tracked": tracked,
        "flow": round(flow, 2),
        "fps": round(fps, 1),
        "fail_streak": fail_streak,
        "kf_event": bool(kf_event),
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


def _run_loop(cam, depth_proc, K, last_cam_t_init, prev_gray_init, stop_fn, print_interval=20):
    vo = VisualOdometry(K)
    vo.reset()
    last_cam_t = last_cam_t_init
    prev_gray = prev_gray_init
    T_WC = np.eye(4)
    prev_Rt = None
    fail_streak = 0
    n_vo_resets = 0
    prev_kf = 0
    frames = []
    path_length = 0.0
    last_ts = time.monotonic()
    fps_smooth = 0.0
    t0 = time.monotonic()

    while not stop_fn():
        s = cam.get_latest()
        if s is None or s[0] <= last_cam_t:
            time.sleep(0.003)
            continue

        t_cam, color, depth_raw = s
        last_cam_t = t_cam
        depth_m = depth_proc.process(depth_raw)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

        now = time.monotonic()
        dt = now - last_ts
        last_ts = now
        fps_smooth = (0.7 * fps_smooth + 0.3 / dt) if fps_smooth > 0 and dt > 0 else (1.0 / dt if dt > 0 else 0.0)

        init_rt = prev_Rt if prev_Rt is not None and np.linalg.norm(prev_Rt[:3, 3]) < 0.5 else None
        success, Rt, confidence = vo.compute(gray, depth_m, init_rt)

        cur_kf = vo._frames_since_key
        kf_event = cur_kf < prev_kf and len(frames) > 0
        prev_kf = cur_kf

        if success and confidence > CONF_THRESHOLD:
            path_length += float(np.linalg.norm(Rt[:3, 3]))
            T_WC = T_WC @ np.linalg.inv(Rt)
            fail_streak = 0
            prev_Rt = Rt.copy()
        else:
            fail_streak += 1
            if fail_streak >= FAIL_STREAK_RESET:
                vo.reset()
                fail_streak = 0
                n_vo_resets += 1

        rec = make_frame_record(t_cam, success, confidence, Rt, T_WC, depth_m, prev_gray, gray, fps_smooth, fail_streak, kf_event)
        frames.append(rec)
        prev_gray = gray

        if len(frames) % print_interval == 0:
            p = rec["pos"]
            e = rec["euler"]
            elapsed = time.monotonic() - t0
            print(
                f"    [{elapsed:5.1f}s] pos=[{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}] "
                f"euler=[{e[0]:+5.1f} {e[1]:+5.1f} {e[2]:+5.1f}] "
                f"conf={rec['conf']:.2f} feat={rec['feat']:3d} fps={fps_smooth:.1f}"
            )

    return frames, path_length, n_vo_resets


def run_static_test(test, cam, depth_proc, K):
    print(f"\n{'='*64}")
    print(f"  {test['label']}")
    print(f"  >> {test['instruction']}")
    print(f"{'='*64}")
    input("  Press Enter when ready...")

    print(f"  Warming up ({WARMUP_S:.0f}s)...")
    _, prev_gray, last_cam_t = warmup_vo(cam, depth_proc, K, WARMUP_S)

    vo = VisualOdometry(K)
    T_WC = np.eye(4)
    prev_Rt = None
    fail_streak = 0
    n_vo_resets = 0
    prev_kf = 0
    frames = []
    depth_buf = []
    last_ts = time.monotonic()
    fps_smooth = 0.0
    duration_s = test["duration_s"]
    t0 = time.monotonic()

    print(f"  Recording {duration_s:.0f}s — STAY STILL!")

    while time.monotonic() - t0 < duration_s:
        s = cam.get_latest()
        if s is None or s[0] <= last_cam_t:
            time.sleep(0.003)
            continue

        t_cam, color, depth_raw = s
        last_cam_t = t_cam
        depth_m = depth_proc.process(depth_raw)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

        now = time.monotonic()
        dt = now - last_ts
        last_ts = now
        fps_smooth = (0.7 * fps_smooth + 0.3 / dt) if fps_smooth > 0 and dt > 0 else (1.0 / dt if dt > 0 else 0.0)

        init_rt = prev_Rt if prev_Rt is not None and np.linalg.norm(prev_Rt[:3, 3]) < 0.5 else None
        success, Rt, confidence = vo.compute(gray, depth_m, init_rt)

        cur_kf = vo._frames_since_key
        kf_event = cur_kf < prev_kf and len(frames) > 0
        prev_kf = cur_kf

        if success and confidence > CONF_THRESHOLD:
            T_WC = T_WC @ np.linalg.inv(Rt)
            fail_streak = 0
            prev_Rt = Rt.copy()
        else:
            fail_streak += 1
            if fail_streak >= FAIL_STREAK_RESET:
                vo.reset()
                fail_streak = 0
                n_vo_resets += 1

        rec = make_frame_record(t_cam, success, confidence, Rt, T_WC, depth_m, prev_gray, gray, fps_smooth, fail_streak, kf_event)
        frames.append(rec)
        prev_gray = gray
        depth_buf.append(depth_m.copy())
        if len(depth_buf) > 60:
            depth_buf.pop(0)

        if len(frames) % 20 == 0:
            p = rec["pos"]
            remaining = duration_s - (time.monotonic() - t0)
            print(f"    [{remaining:4.1f}s left] pos=[{p[0]:+.4f} {p[1]:+.4f} {p[2]:+.4f}] conf={rec['conf']:.2f} fps={fps_smooth:.1f}")

    dtn = {}
    if len(depth_buf) >= 10:
        stack = np.stack(depth_buf, axis=0)
        av = np.all(stack > 0, axis=0)
        n_av = int(av.sum())
        if n_av >= 100:
            pstd = stack[:, av].std(axis=0)
            dtn = {
                "n_frames": len(depth_buf),
                "n_always_valid": n_av,
                "std_mean_mm": round(float(pstd.mean() * 1000), 3),
                "std_median_mm": round(float(np.median(pstd) * 1000), 3),
                "std_p95_mm": round(float(np.percentile(pstd, 95) * 1000), 3),
                "pct_gt_5mm": round(float((pstd > 0.005).mean() * 100), 2),
                "pct_gt_10mm": round(float((pstd > 0.010).mean() * 100), 2),
            }

    return {
        "id": test["id"],
        "label": test["label"],
        "type": "static",
        "duration_s": round(time.monotonic() - t0, 2),
        "n_vo_resets": n_vo_resets,
        "frames": frames,
        "depth_temporal_noise": dtn,
        "vo_path_length_m": 0.0,
        "actual_distance_m": None,
    }


def run_motion_test(test, cam, depth_proc, K):
    print(f"\n{'='*64}")
    print(f"  {test['label']}  [{test['type']}]")
    print(f"  >> {test['instruction']}")
    print(f"{'='*64}")
    input("  Press Enter when ready...")

    print(f"  Warming up ({WARMUP_S:.0f}s)...")
    _, prev_gray, last_cam_t = warmup_vo(cam, depth_proc, K, WARMUP_S)

    input("  Press Enter to START recording...")
    print("  Recording... Press Enter when done.\n")

    stop_flag = threading.Event()
    threading.Thread(target=lambda: (input(), stop_flag.set()), daemon=True).start()

    t0 = time.monotonic()
    frames, path_length, n_vo_resets = _run_loop(cam, depth_proc, K, last_cam_t, prev_gray, stop_flag.is_set)
    duration_s = round(time.monotonic() - t0, 2)

    actual_dist = None
    if test["type"] == "translation_scale":
        raw = input("\n  Enter ACTUAL distance moved in meters (e.g. 3.5, blank to skip): ").strip()
        if raw:
            actual_dist = float(raw)

    n_ok = sum(1 for f in frames if f["vo_ok"])
    avg_conf = float(np.mean([f["conf"] for f in frames])) if frames else 0.0
    print(f"  Done: {len(frames)} frames  VO={100*n_ok/max(1,len(frames)):.1f}%  conf={avg_conf:.3f}  path={path_length*100:.1f}cm")

    return {
        "id": test["id"],
        "label": test["label"],
        "type": test["type"],
        "duration_s": duration_s,
        "n_vo_resets": n_vo_resets,
        "frames": frames,
        "depth_temporal_noise": {},
        "vo_path_length_m": round(path_length, 4),
        "actual_distance_m": actual_dist,
    }


def _pearson(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 5 or x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _diagnose_explosion(frames, idx):
    causes = []
    lo = max(0, idx - CONTEXT_WINDOW)
    hi = min(len(frames) - 1, idx + CONTEXT_WINDOW)

    window_before = frames[max(0, idx - CONTEXT_WINDOW):idx]
    f_bomb = frames[idx]

    if window_before:
        confs_before = [f["conf"] for f in window_before]
        if np.mean(confs_before) < 0.35:
            causes.append("low confidence in preceding frames")
        feats_before = [f["feat"] for f in window_before]
        if np.mean(feats_before) < 60:
            causes.append(f"feature starvation (avg {np.mean(feats_before):.0f} features)")
        if any(not f["vo_ok"] for f in window_before):
            causes.append("VO failures in preceding frames")

    if f_bomb["kf_event"]:
        causes.append("KEYFRAME TRANSITION at explosion frame")
    if not f_bomb["vo_ok"]:
        causes.append("VO failed on this frame")
    if f_bomb["flow"] > 15.0:
        causes.append(f"fast motion ({f_bomb['flow']:.1f}px optical flow)")
    if f_bomb["d_frac"] < 0.5:
        causes.append(f"poor depth coverage ({f_bomb['d_frac']*100:.0f}% valid)")
    if f_bomb["conf"] > 0.7 and f_bomb["vo_ok"] and not causes:
        causes.append("unexplained (high conf + ok VO = possible depth scale error)")

    lines = []
    for ci in range(lo, hi + 1):
        cf = frames[ci]
        tags = ""
        if ci == idx:
            tags = "  ← EXPLOSION"
        elif cf["kf_event"]:
            tags = "  ← KF"
        elif not cf["vo_ok"]:
            tags = "  ← FAIL"
        elif cf["conf"] < 0.25 and cf["vo_ok"]:
            tags = "  ← LOW CONF"
        lines.append(
            f"      [{ci:4d}] conf={cf['conf']:.2f}  feat={cf['feat']:3d}  "
            f"flow={cf['flow']:5.1f}px  step={cf['step_t_norm']*1000:8.2f}mm  "
            f"kf={int(cf['kf_event'])}  fail_str={cf['fail_streak']}{tags}"
        )
    return causes, lines


def analyze_test(result, issues):
    frames = result["frames"]
    if not frames:
        print(f"  (no frames recorded)")
        return

    n = len(frames)
    n_ok = sum(1 for f in frames if f["vo_ok"])
    vo_pct = 100.0 * n_ok / max(1, n)
    confs = np.array([f["conf"] for f in frames])
    step_norms = np.array([f["step_t_norm"] for f in frames])
    positions = np.array([f["pos"] for f in frames])
    eulers = np.array([f["euler"] for f in frames])
    pos_norms = np.linalg.norm(positions, axis=1)
    fps_vals = np.array([f["fps"] for f in frames if f["fps"] > 0])
    n_kf = sum(1 for f in frames if f["kf_event"])
    n_resets = result["n_vo_resets"]
    dur = result["duration_s"] or 1.0

    mean_fps = float(fps_vals.mean()) if len(fps_vals) else 0.0
    peak_pos = float(pos_norms.max())
    peak_idx = int(np.argmax(pos_norms))
    final_pos = positions[-1]
    closure_err = float(np.linalg.norm(final_pos))
    total_rot = float(np.sum([f["step_r_deg"] for f in frames]))

    print(f"  Frames: {n}  Duration: {dur:.1f}s  AvgFPS: {mean_fps:.1f}  MinFPS: {fps_vals.min():.1f}")
    print(f"  VO success: {n_ok}/{n} ({vo_pct:.1f}%)  Resets: {n_resets}  KF events: {n_kf}")
    print(f"  Confidence: mean={confs.mean():.3f}  min={confs.min():.3f}  p10={np.percentile(confs,10):.3f}")

    ok_steps = step_norms[np.array([f["vo_ok"] for f in frames], dtype=bool)]
    if len(ok_steps) > 0:
        print(f"  Step |t|: mean={ok_steps.mean()*1000:.2f}mm  std={ok_steps.std()*1000:.2f}mm  p99={np.percentile(ok_steps,99)*1000:.2f}mm")

    if mean_fps < 3.0:
        issues.append(f"[{result['id']}] Very low FPS ({mean_fps:.1f}). Large frame gaps make VO hard.")
    if vo_pct < 80:
        issues.append(f"[{result['id']}] Low VO success rate ({vo_pct:.1f}%). Tracking unreliable.")
    if n_resets > 0:
        issues.append(f"[{result['id']}] {n_resets} VO reset(s) — pipeline lost tracking entirely.")

    if result["type"] == "static":
        drift_rate = peak_pos / dur * 1000.0
        print(f"\n  DRIFT:  peak={peak_pos*1000:.2f}mm  rate={drift_rate:.2f}mm/s  final={closure_err*1000:.2f}mm")
        dtn = result.get("depth_temporal_noise", {})
        if dtn:
            print(f"  DEPTH NOISE:  mean={dtn.get('std_mean_mm',0):.2f}mm  p95={dtn.get('std_p95_mm',0):.2f}mm  >5mm:{dtn.get('pct_gt_5mm',0):.1f}%")
        if peak_pos > 0.010:
            issues.append(f"[static] Drift {peak_pos*1000:.0f}mm in {dur:.0f}s ({drift_rate:.1f}mm/s). High VO noise floor.")
        if dtn and dtn.get("std_mean_mm", 0) > 3.0:
            issues.append(f"[static] Depth noise {dtn['std_mean_mm']:.1f}mm mean std. Corrupts 3D correspondences.")

    elif result["type"] == "rotation_loop":
        mm_per_deg = peak_pos * 1000 / max(total_rot, 1.0)
        print(f"\n  ROTATION:  total_rot={total_rot:.1f}°  spurious_t_peak={peak_pos*1000:.1f}mm  ({mm_per_deg:.2f}mm/deg)")
        print(f"  CLOSURE:  final_pos=[{final_pos[0]:+.4f} {final_pos[1]:+.4f} {final_pos[2]:+.4f}]m  err={closure_err*1000:.1f}mm")
        euler_range = eulers.max(axis=0) - eulers.min(axis=0)
        print(f"  EULER RANGE:  [{euler_range[0]:.1f} {euler_range[1]:.1f} {euler_range[2]:.1f}]deg")
        if total_rot < 200:
            issues.append(f"[yaw_360] Only {total_rot:.0f}° of rotation recorded. Was the test completed?")
        if mm_per_deg > 3.0:
            issues.append(f"[yaw_360] Spurious translation {mm_per_deg:.1f}mm/deg. VO conflates rotation with translation.")
        if closure_err > 0.05:
            issues.append(f"[yaw_360] Loop closure error {closure_err*1000:.0f}mm after {total_rot:.0f}° rotation.")

    elif result["type"] == "translation_loop":
        path = result.get("vo_path_length_m", 0)
        print(f"\n  LOOP CLOSURE:  error={closure_err*1000:.1f}mm  peak_dev={peak_pos*1000:.1f}mm  peak_at_t={frames[peak_idx]['t']-frames[0]['t']:.1f}s")
        print(f"  PATH:  VO_path={path*100:.1f}cm")
        pv = positions[peak_idx]
        dom = int(np.argmax(np.abs(pv)))
        print(f"  PEAK VEC:  [{pv[0]*100:+.1f} {pv[1]*100:+.1f} {pv[2]*100:+.1f}]cm  dominant={AXIS_LABELS[dom]}")

        n_q = n // 4
        if n_q > 0:
            q_errs = [float(pos_norms[min((i+1)*n_q, n-1)]*1000) for i in range(4)]
            print(f"  DRIFT PER QUARTILE:  Q1={q_errs[0]:.0f}mm  Q2={q_errs[1]:.0f}mm  Q3={q_errs[2]:.0f}mm  Q4={q_errs[3]:.0f}mm")

        if closure_err > 0.05:
            issues.append(f"[{result['id']}] Loop closure error {closure_err*1000:.0f}mm. Drift accumulates during circle.")

    elif result["type"] == "translation_scale":
        path = result.get("vo_path_length_m", 0)
        actual = result.get("actual_distance_m")
        pv = positions[peak_idx]
        dom = int(np.argmax(np.abs(pv)))
        dom_frac = abs(float(pv[dom])) / max(peak_pos, 1e-6) * 100
        print(f"\n  TRANSLATION:  VO_path={path*100:.1f}cm  peak_pos={peak_pos*100:.1f}cm")
        print(f"  AXIS PURITY:  dominant={AXIS_LABELS[dom]}  purity={dom_frac:.1f}%")
        print(f"  FINAL:  [{final_pos[0]*100:+.1f} {final_pos[1]*100:+.1f} {final_pos[2]*100:+.1f}]cm")
        if actual:
            scale = path / actual if actual > 0 else 0.0
            scale_peak = peak_pos / actual if actual > 0 else 0.0
            print(f"  SCALE (path/actual):  {scale:.3f}x  SCALE (peak/actual):  {scale_peak:.3f}x")
            if scale < 0.5 or scale > 2.0:
                issues.append(f"[translate_straight] Scale factor {scale:.2f}x (expected ~1.0). VO badly mis-estimates distance.")
            if dom_frac < 75:
                issues.append(f"[translate_straight] Axis purity {dom_frac:.0f}%. Large leakage into non-dominant axes.")

    print(f"\n  CONFIDENCE CALIBRATION:")
    ok_frames = [f for f in frames if f["vo_ok"]]
    if len(ok_frames) >= 20:
        r_cs = _pearson([f["conf"] for f in ok_frames], [f["step_t_norm"] for f in ok_frames])
        high_t = np.mean([f["step_t_norm"] for f in ok_frames if f["conf"] > 0.6]) * 1000
        low_t = np.mean([f["step_t_norm"] for f in ok_frames if f["conf"] < 0.3]) * 1000 if any(f["conf"] < 0.3 for f in ok_frames) else 0.0
        interp = "USEFUL signal" if r_cs < -0.3 else ("weak" if r_cs < -0.15 else "NOT predictive (miscalibrated?)")
        print(f"    r(conf, step_t)={r_cs:+.3f}  high_conf_avg={high_t:.2f}mm  low_conf_avg={low_t:.2f}mm  → {interp}")

    print(f"\n  EXPLOSION DETECTION  (threshold: max({EXPLOSION_FLOOR_MM}mm, {EXPLOSION_SIGMA}σ above mean))")
    if len(ok_frames) >= 10:
        ok_sn = np.array([f["step_t_norm"] for f in ok_frames[1:]])
        thr = max(ok_sn.mean() + EXPLOSION_SIGMA * ok_sn.std(), EXPLOSION_FLOOR_MM / 1000.0)
        bomb_idxs = [i for i, f in enumerate(frames) if f["step_t_norm"] > thr and i > 0]

        if not bomb_idxs:
            print(f"    None detected. Baseline: mean={ok_sn.mean()*1000:.2f}mm  std={ok_sn.std()*1000:.2f}mm")
        else:
            print(f"    {len(bomb_idxs)} explosion(s) found. Threshold: {thr*1000:.1f}mm. Showing first 5:")
            issues.append(f"[{result['id']}] {len(bomb_idxs)} explosion(s) (single-frame jumps >{thr*1000:.0f}mm).")

            for bomb_n, idx in enumerate(bomb_idxs[:5]):
                f_bomb = frames[idx]
                causes, ctx_lines = _diagnose_explosion(frames, idx)
                cause_str = ", ".join(causes) if causes else "unknown"
                print(f"\n    #{bomb_n+1}  frame={idx}  step={f_bomb['step_t_norm']*1000:.1f}mm")
                print(f"    CAUSE(S): {cause_str}")
                for ln in ctx_lines:
                    print(ln)
    else:
        print(f"    Not enough frames for explosion analysis.")


def run_analysis(all_results, meta):
    cam = meta["camera"]
    vp = meta["vo_params"]

    print(f"\n\n{'='*70}")
    print(f"  SLAM ADVANCED DIAGNOSTIC REPORT")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")
    print(f"  Camera: {cam['width']}x{cam['height']}@{cam['fps']}fps")
    print(f"  Intrinsics: fx={cam['fx']:.2f}  fy={cam['fy']:.2f}  cx={cam['cx']:.2f}  cy={cam['cy']:.2f}")
    print(f"  VO: iter={vp['iter_counts']}  gradients={vp['min_gradient_magnitudes']}  "
          f"maxPts={vp.get('max_points_part','?')}  maxDepthDiff={vp.get('max_depth_diff','?')}m")
    print(f"  VO limits: step_t<{vp['max_step_translation']}m  step_r<{vp['max_step_rotation_deg']:.0f}deg  "
          f"kf_max={vp['keyframe_max_frames']} frames")

    all_issues = []

    for result in all_results:
        print(f"\n{'─'*70}")
        print(f"  TEST: {result['label'].upper()}  [{result['type']}]")
        print(f"{'─'*70}")
        analyze_test(result, all_issues)

    print(f"\n\n{'='*70}")
    print(f"  ROOT CAUSE SUMMARY")
    print(f"{'='*70}")

    if not all_issues:
        print("  No significant issues found. Pipeline appears healthy.")
    else:
        for i, issue in enumerate(all_issues):
            print(f"  {i+1:2d}. {issue}")

    print(f"\n  INTERPRETATION GUIDE:")

    results_by_id = {r["id"]: r for r in all_results}

    static = results_by_id.get("static")
    yaw = results_by_id.get("yaw_360")
    circ_fb = results_by_id.get("circle_fb")
    circ_ud = results_by_id.get("circle_ud")
    trans = results_by_id.get("translate_straight")

    static_drift_mm = 0.0
    if static and static["frames"]:
        pos = np.array([f["pos"] for f in static["frames"]])
        static_drift_mm = float(np.linalg.norm(pos, axis=1).max() * 1000)

    yaw_mmpd = 0.0
    if yaw and yaw["frames"]:
        total_rot = sum(f["step_r_deg"] for f in yaw["frames"])
        peak_p = max(np.linalg.norm(f["pos"]) for f in yaw["frames"])
        yaw_mmpd = peak_p * 1000 / max(total_rot, 1.0)

    print(f"    Static drift:          {static_drift_mm:.1f}mm  {'→ noise floor OK' if static_drift_mm < 10 else '→ too high, VO is jittery at rest'}")
    if yaw and yaw["frames"]:
        print(f"    Yaw spurious t:        {yaw_mmpd:.2f}mm/deg  {'→ good coupling' if yaw_mmpd < 1.0 else '→ rotation leaks into translation'}")
    for r in [circ_fb, circ_ud]:
        if r and r["frames"]:
            pos = np.array([f["pos"] for f in r["frames"]])
            cl = float(np.linalg.norm(pos[-1]))
            print(f"    {r['label']:<35} closure={cl*1000:.0f}mm  {'→ OK' if cl < 0.03 else '→ drift accumulates'}")
    if trans and trans["frames"] and trans.get("actual_distance_m"):
        path = trans["vo_path_length_m"]
        actual = trans["actual_distance_m"]
        scale = path / actual if actual else 0
        print(f"    Translation scale:     {scale:.3f}x  {'→ accurate' if 0.8 < scale < 1.2 else '→ WRONG — VO mis-estimates depth'}")

    print(f"\n  FAILURE MODE GUIDE:")
    print(f"    Explosions after KF event  → keyframe pose discontinuity, reduce kf_rotation_deg_thr")
    print(f"    Explosions after VO fails  → tracking lost, increase max_step_translation or fix scene")
    print(f"    High static drift          → VO noise floor too high, improve scene texture/lighting")
    print(f"    High yaw spurious t        → depth noise or intrinsic error causes rot/trans confusion")
    print(f"    Bad scale factor           → depth scale miscalibrated or wrong depth_scale value")
    print(f"    Low FPS (<3)               → frames too far apart, VO can't track inter-frame motion")
    print(f"    Feature count < 50         → scene is textureless, VO cannot track reliably")
    print(f"{'='*70}")


def main():
    cam = RealSenseThread(width=CAM_WIDTH, height=CAM_HEIGHT, fps=CAM_FPS)
    print("Starting camera...")
    cam.start()
    time.sleep(0.5)

    intr = cam.color_intrinsics
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
    depth_proc = DepthProcessor(depth_scale=cam.depth_scale)

    vo_ref = VisualOdometry(K)
    meta = {
        "timestamp": datetime.now().isoformat(),
        "camera": {
            "width": CAM_WIDTH, "height": CAM_HEIGHT, "fps": CAM_FPS,
            "fx": float(intr.fx), "fy": float(intr.fy),
            "cx": float(intr.ppx), "cy": float(intr.ppy),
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
            "confidence_threshold": CONF_THRESHOLD,
            "fail_streak_reset": FAIL_STREAK_RESET,
        },
        "depth_proc": {"filter": "median_ksize5_uint16", "min_depth": float(depth_proc.min_depth), "max_depth": float(depth_proc.max_depth)},
    }
    del vo_ref

    all_results = []
    for test in TESTS:
        if test["type"] == "static":
            result = run_static_test(test, cam, depth_proc, K)
        else:
            result = run_motion_test(test, cam, depth_proc, K)
        all_results.append(result)

    def _json_default(obj):
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Not serializable: {type(obj).__name__}")

    with open(OUTPUT_PATH, "w") as f:
        json.dump({"metadata": meta, "results": all_results}, f, indent=1, default=_json_default)
    print(f"\nData saved to: {OUTPUT_PATH}")

    run_analysis(all_results, meta)

    cam.stop()
    print("\nDone.")


if __name__ == "__main__":
    main()
