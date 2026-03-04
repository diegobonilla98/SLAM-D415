import glob
import json

import numpy as np

latest = sorted(glob.glob("vo_diagnostic_*.json"))
DATA_PATH = latest[-1] if latest else "vo_diagnostic.json"

with open(DATA_PATH) as f:
    data = json.load(f)

meta = data["metadata"]
tests_by_name = {t["name"]: t for t in data["tests"]}


def test_type(t):
    stored = t.get("type", "")
    if stored:
        return stored
    if t["name"] == "static":
        return "static"
    if t["name"].startswith("translate_"):
        return "translation"
    return "rotation"


rotation_tests  = [t for t in data["tests"] if test_type(t) == "rotation"]
translation_tests = [t for t in data["tests"] if test_type(t) == "translation"]

ROTATION_PAIRS = meta.get("rotation_pairs", [
    ["yaw_left",    "yaw_right",         "Yaw L/R"],
    ["pitch_up",    "pitch_down",        "Pitch U/D"],
    ["roll_cw",     "roll_ccw",          "Roll CW/CCW"],
])
TRANSLATION_PAIRS = meta.get("translation_pairs", [
    ["translate_left",    "translate_right",    "Left/Right"],
    ["translate_up",      "translate_down",     "Up/Down"],
    ["translate_forward", "translate_backward", "Fwd/Back"],
])

AXIS_LABELS = ["X(left)", "Y(up)", "Z(fwd)"]


def sep(title=""):
    if title:
        print(f"\n{'─' * 70}")
        print(f"  {title}")
        print(f"{'─' * 70}")
    else:
        print(f"{'─' * 70}")


def pearson(x, y):
    if len(x) < 5:
        return float("nan")
    x, y = np.array(x), np.array(y)
    sx, sy = x.std(), y.std()
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def test_stats(t):
    frames = t["frames"]
    if not frames:
        return None
    n = len(frames)
    n_ok = sum(1 for f in frames if f["vo_ok"])
    vo_pct = 100 * n_ok / max(1, n)
    positions = np.array([f["pos"] for f in frames])
    eulers = np.array([f["euler"] for f in frames])
    pos_norms = np.linalg.norm(positions, axis=1)
    peak_idx = int(np.argmax(pos_norms))
    peak_pos = float(pos_norms[peak_idx])
    peak_vec = positions[peak_idx]
    return_err = float(pos_norms[-1])
    avg_conf = float(np.mean([f["conf"] for f in frames]))
    euler_range = eulers.max(axis=0) - eulers.min(axis=0)
    max_rot = float(euler_range.max())
    return {
        "n": n, "vo_pct": vo_pct, "avg_conf": avg_conf,
        "peak_pos": peak_pos, "peak_vec": peak_vec,
        "return_err": return_err, "max_rot": max_rot,
        "positions": positions, "eulers": eulers,
        "pos_norms": pos_norms,
    }


print(f"\n{'=' * 70}")
print(f"  RGB-D VISUAL ODOMETRY DIAGNOSTIC REPORT")
print(f"  Source: {DATA_PATH}")
print(f"  Recorded: {meta['timestamp']}")
print(f"{'=' * 70}")

sep("1. HARDWARE & VO CONFIGURATION")
cam = meta["camera"]
vp = meta["vo_params"]
dp = meta["depth_proc"]
print(f"  Camera: {cam['width']}x{cam['height']}@{cam['fps']}fps")
print(f"  Intrinsics: fx={cam['fx']:.2f}  fy={cam['fy']:.2f}  cx={cam['cx']:.2f}  cy={cam['cy']:.2f}")
print(f"  Depth scale: {cam['depth_scale']}")
vo_method = vp.get("method", "rgbd_odometry")
print(f"  VO method: {vo_method}")
print(f"  VO depth range: [{vp['min_depth']}, {vp['max_depth']}]m")
if vo_method == "lk_pnp_ransac":
    print(f"  VO features: max={vp.get('max_features','?')}  min_inliers={vp.get('min_inliers','?')}  "
          f"reproj_err={vp.get('reprojection_error','?')}px  ransac_iter={vp.get('ransac_iters','?')}")
    print(f"  KF policy: min_tracked={vp.get('kf_min_tracked','?')}  max_frames={vp.get('kf_max_frames','?')}  "
          f"max_t={vp.get('kf_max_translation','?')}m  max_r={vp.get('kf_max_rotation_deg','?')}deg")
else:
    print(f"  VO: iter={vp.get('iter_counts','?')}  gradients={vp.get('min_gradient_magnitudes','?')}  "
          f"maxPtsPart={vp.get('max_points_part', '?')}  maxDepthDiff={vp.get('max_depth_diff', '?')}m")
    print(f"  VO limits: max_step_t={vp.get('max_step_translation','?')}m  max_step_r={vp.get('max_step_rotation_deg','?')}deg")
    print(f"  VO keyframe: max_frames={vp.get('keyframe_max_frames','?')}  t_thr={vp.get('keyframe_translation_thr','?')}m  "
          f"r_thr={vp.get('keyframe_rotation_deg_thr','?')}deg")
print(f"  VO confidence threshold: {vp.get('confidence_threshold', 0.25)}")
dp_filter = dp.get("filter", None)
if dp_filter and dp_filter != "none":
    print(f"  DepthProc: filter={dp_filter}  depth=[{dp.get('min_depth', '?')}, {dp.get('max_depth', '?')}]m")
elif dp_filter == "none" or (dp_filter is None and dp.get("bilateral_d") is None):
    print(f"  DepthProc: filter=none  depth=[{dp.get('min_depth', '?')}, {dp.get('max_depth', '?')}]m")
else:
    tb = dp.get("temporal_blending", dp.get("temporal_alpha", "disabled"))
    print(
        f"  DepthProc: temporal={tb}  bilateral_d={dp.get('bilateral_d', '?')}  "
        f"sigma_c={dp.get('bilateral_sigma_color', '?')}  sigma_s={dp.get('bilateral_sigma_space', '?')}"
    )
rs_filt = meta.get("rs_filters", {})
if rs_filt:
    sp = rs_filt.get("spatial", {})
    tp = rs_filt.get("temporal", {})
    if sp:
        print(f"  RS spatial: mag={sp.get('magnitude')}  alpha={sp.get('smooth_alpha')}  delta={sp.get('smooth_delta')}")
    if tp:
        print(f"  RS temporal: alpha={tp.get('smooth_alpha')}  delta={tp.get('smooth_delta')}")
print(f"  Gravity baseline: {meta.get('gravity_baseline', '?')} m/s²")

sep("2. STATIC TEST — BASELINE DRIFT")
if "static" in tests_by_name:
    st = tests_by_name["static"]
    frames = st["frames"]
    n = len(frames)
    dur = st["duration_s"]
    n_ok = sum(1 for f in frames if f["vo_ok"])
    confs = [f["conf"] for f in frames]
    positions = np.array([f["pos"] for f in frames])
    step_norms = np.array([f["step_t_norm"] for f in frames])
    pos_norms = np.linalg.norm(positions, axis=1)
    max_drift = float(pos_norms.max())
    final_drift = float(pos_norms[-1]) if n > 0 else 0.0

    print(f"  Frames: {n} over {dur:.1f}s  ({n / dur:.1f} fps)")
    print(f"  VO success: {n_ok}/{n} ({100 * n_ok / max(1, n):.1f}%)")
    print(f"  Confidence: mean={np.mean(confs):.3f}  min={np.min(confs):.3f}  max={np.max(confs):.3f}")
    print()
    print(f"  Max position drift:   {max_drift * 1000:.2f} mm")
    print(f"  Final position drift: {final_drift * 1000:.2f} mm")
    print(f"  Final position: [{positions[-1, 0]:+.5f}, {positions[-1, 1]:+.5f}, {positions[-1, 2]:+.5f}]")
    print()
    print(
        f"  Per-frame step |t|: mean={step_norms.mean() * 1000:.3f}mm  "
        f"max={step_norms.max() * 1000:.3f}mm  std={step_norms.std() * 1000:.3f}mm"
    )
    eulers = np.array([f["euler"] for f in frames])
    euler_range = eulers.max(axis=0) - eulers.min(axis=0)
    print(f"  Euler range: [{euler_range[0]:.3f}, {euler_range[1]:.3f}, {euler_range[2]:.3f}] deg")

    if max_drift < 0.003:
        print("\n  VERDICT: Excellent. < 3mm drift while static.")
    elif max_drift < 0.010:
        print("\n  VERDICT: Acceptable. < 10mm drift while static.")
    elif max_drift < 0.030:
        print("\n  VERDICT: Moderate drift. VO has baseline noise.")
    else:
        print(f"\n  VERDICT: HIGH DRIFT ({max_drift * 1000:.1f}mm). VO is unreliable even when still.")

    dtn = st.get("depth_temporal_noise", {})
    if dtn:
        print()
        print(
            f"  Depth temporal noise ({dtn.get('n_frames', '?')} frames, "
            f"{dtn.get('n_always_valid', '?')} pixels always valid):"
        )
        print(
            f"    Per-pixel std: mean={dtn.get('std_mean_mm', 0):.2f}mm  "
            f"median={dtn.get('std_median_mm', 0):.2f}mm  "
            f"p95={dtn.get('std_p95_mm', 0):.2f}mm"
        )
        print(
            f"    Pixels > 5mm: {dtn.get('pct_gt_5mm', 0):.1f}%  "
            f"> 10mm: {dtn.get('pct_gt_10mm', 0):.1f}%"
        )
        mean_noise = dtn.get("std_mean_mm", 0)
        if mean_noise < 2.0:
            print("    VERDICT: Low depth noise.")
        elif mean_noise < 5.0:
            print("    VERDICT: Moderate depth noise.")
        else:
            print(f"    VERDICT: HIGH DEPTH NOISE ({mean_noise:.1f}mm). Corrupts VO 3D correspondences.")
else:
    print("  No static test found.")

sep("3. ROTATION TESTS — SPURIOUS TRANSLATION PER DIRECTION")
print("  Position should stay at [0,0,0] during pure rotation.")
print()
print(
    f"  {'Test':<16} {'Frames':>6} {'VO%':>5} {'MaxRot':>7} {'PeakPos':>8} "
    f"{'ReturnErr':>9} {'mm/deg':>7} {'AvgConf':>8}"
)
print(
    f"  {'-' * 16} {'-' * 6} {'-' * 5} {'-' * 7} {'-' * 8} "
    f"{'-' * 9} {'-' * 7} {'-' * 8}"
)

all_mm_per_deg = []
rot_stats = {}
for t in rotation_tests:
    s = test_stats(t)
    if s is None:
        continue
    rot_stats[t["name"]] = s
    mm_per_deg = (s["peak_pos"] * 1000 / s["max_rot"]) if s["max_rot"] > 1.0 else float("nan")
    if not np.isnan(mm_per_deg):
        all_mm_per_deg.append(mm_per_deg)
    print(
        f"  {t['name']:<16} {s['n']:>6} {s['vo_pct']:>4.0f}% {s['max_rot']:>6.1f}° "
        f"{s['peak_pos'] * 1000:>7.1f}mm {s['return_err'] * 1000:>8.1f}mm "
        f"{mm_per_deg:>6.2f} {s['avg_conf']:>7.3f}"
    )

if all_mm_per_deg:
    avg_ratio = np.mean(all_mm_per_deg)
    print(f"\n  Average spurious translation: {avg_ratio:.2f} mm/deg of rotation")
    if avg_ratio < 0.5:
        print("  VERDICT: Excellent. Minimal rotation-translation coupling.")
    elif avg_ratio < 2.0:
        print("  VERDICT: Acceptable.")
    elif avg_ratio < 5.0:
        print("  VERDICT: PROBLEMATIC. Significant spurious translation from rotation.")
    else:
        print("  VERDICT: SEVERE. VO cannot distinguish rotation from translation.")

print()
print("  SYMMETRY CHECK (left vs right, up vs down, cw vs ccw):")
print(f"  {'Pair':<14} {'Test A':>16} {'mm/deg A':>9} {'Test B':>16} {'mm/deg B':>9} {'Ratio':>7} {'Verdict'}")
print(f"  {'-' * 14} {'-' * 16} {'-' * 9} {'-' * 16} {'-' * 9} {'-' * 7} {'-' * 10}")
for pair in ROTATION_PAIRS:
    a_name, b_name, label = pair[0], pair[1], pair[2]
    sa = rot_stats.get(a_name)
    sb = rot_stats.get(b_name)
    if sa is None or sb is None:
        print(f"  {label:<14}  (missing data)")
        continue
    mmpd_a = (sa["peak_pos"] * 1000 / sa["max_rot"]) if sa["max_rot"] > 1.0 else float("nan")
    mmpd_b = (sb["peak_pos"] * 1000 / sb["max_rot"]) if sb["max_rot"] > 1.0 else float("nan")
    ratio = max(mmpd_a, mmpd_b) / max(min(mmpd_a, mmpd_b), 0.001) if not (np.isnan(mmpd_a) or np.isnan(mmpd_b)) else float("nan")
    verdict = "OK" if ratio < 1.5 else ("ASYMMETRIC" if ratio < 3.0 else "VERY ASYMMETRIC")
    print(
        f"  {label:<14} {a_name:>16} {mmpd_a:>8.2f}  {b_name:>16} {mmpd_b:>8.2f} {ratio:>6.2f}x  {verdict}"
    )

sep("4. ROTATION — PER-DIRECTION TRANSLATION BIAS")
print("  Is spurious translation systematic (same direction each frame) or random?\n")
for t in rotation_tests:
    frames = t["frames"]
    moving = [f for f in frames if f["vo_ok"] and f["step_r_deg"] > 0.5]
    if len(moving) < 5:
        continue
    step_ts = np.array([f["step_t"] for f in moving])
    norms = np.linalg.norm(step_ts, axis=1, keepdims=True)
    dirs = step_ts / np.maximum(norms, 1e-10)
    mean_dir = dirs.mean(axis=0)
    consistency = float(np.linalg.norm(mean_dir))
    dominant = AXIS_LABELS[int(np.argmax(np.abs(mean_dir)))]
    mean_step = step_ts.mean(axis=0)
    bias_mm = np.linalg.norm(mean_step) * 1000
    print(
        f"  {t['name']:<16}: bias={bias_mm:.2f}mm/frame  consistency={consistency:.3f}  "
        f"dominant={dominant}  mean_step=[{mean_step[0]:+.4f} {mean_step[1]:+.4f} {mean_step[2]:+.4f}]"
    )
    if consistency > 0.5:
        print(f"    → SYSTEMATIC bias toward {dominant}. Possible depth calibration or intrinsic error.")
    else:
        print(f"    → Mostly random noise.")

sep("5. TRANSLATION TESTS — SCALE & AXIS ACCURACY")
print("  Expected ~10cm motion, camera returns to start. Hand-moved so error expected.")
print("  PeakPos  = max |position| during test  (should be ~10cm)")
print("  ReturnErr = final |position| after return  (should be ~0cm)")
print("  Purity   = % of peak motion in dominant axis  (higher = less axis leakage)")
print()
print(
    f"  {'Test':<20} {'PeakPos':>8} {'DomAxis':>8} {'Purity':>7} "
    f"{'ReturnErr':>9} {'VO%':>5} {'AvgConf':>8}"
)
print(
    f"  {'-' * 20} {'-' * 8} {'-' * 8} {'-' * 7} "
    f"{'-' * 9} {'-' * 5} {'-' * 8}"
)

trans_stats = {}
for t in translation_tests:
    s = test_stats(t)
    if s is None:
        continue
    trans_stats[t["name"]] = s
    dom_idx = int(np.argmax(np.abs(s["peak_vec"])))
    dom_axis = AXIS_LABELS[dom_idx]
    purity = abs(float(s["peak_vec"][dom_idx])) / max(float(s["peak_pos"]), 1e-6) * 100
    print(
        f"  {t['name']:<20} {s['peak_pos'] * 100:>7.1f}cm {dom_axis:>8} {purity:>6.1f}% "
        f"{s['return_err'] * 100:>8.1f}cm {s['vo_pct']:>4.0f}% {s['avg_conf']:>7.3f}"
    )

if trans_stats:
    peaks = [s["peak_pos"] for s in trans_stats.values()]
    returns = [s["return_err"] for s in trans_stats.values()]
    mean_peak = np.mean(peaks)
    scale = mean_peak / 0.10
    print()
    print(f"  Mean peak across all translation tests: {mean_peak * 100:.1f}cm  (expected ~10cm)")
    print(f"  Mean return error: {np.mean(returns) * 100:.1f}cm")
    if scale < 0.5:
        print(f"  SCALE: {scale:.2f}x — VO severely under-estimates translation. Tracking likely failing.")
    elif scale < 0.8:
        print(f"  SCALE: {scale:.2f}x — VO under-estimates translation.")
    elif scale > 1.5:
        print(f"  SCALE: {scale:.2f}x — VO over-estimates translation.")
    elif scale > 1.2:
        print(f"  SCALE: {scale:.2f}x — VO slightly over-estimates translation.")
    else:
        print(f"  SCALE: {scale:.2f}x — Translation scale looks reasonable.")

print()
print("  SYMMETRY CHECK (opposing directions should give similar peak positions):")
print(
    f"  {'Pair':<14} {'Test A':>20} {'Peak A':>7} {'Test B':>20} {'Peak B':>7} "
    f"{'Ratio':>7} {'Verdict'}"
)
print(
    f"  {'-' * 14} {'-' * 20} {'-' * 7} {'-' * 20} {'-' * 7} "
    f"{'-' * 7} {'-' * 10}"
)
for pair in TRANSLATION_PAIRS:
    a_name, b_name, label = pair[0], pair[1], pair[2]
    sa = trans_stats.get(a_name)
    sb = trans_stats.get(b_name)
    if sa is None or sb is None:
        print(f"  {label:<14}  (missing data)")
        continue
    pa = sa["peak_pos"] * 100
    pb = sb["peak_pos"] * 100
    ratio = max(pa, pb) / max(min(pa, pb), 0.001)
    verdict = "OK" if ratio < 1.4 else ("ASYMMETRIC" if ratio < 2.5 else "VERY ASYMMETRIC")
    print(
        f"  {label:<14} {a_name:>20} {pa:>6.1f}cm {b_name:>20} {pb:>6.1f}cm "
        f"{ratio:>6.2f}x  {verdict}"
    )

sep("6. TRANSLATION — AXIS LEAKAGE DETAIL")
print("  Shows how much motion leaks into wrong axes during each translation test.")
print(f"  {'Test':<20}  {'X(left)':>9}  {'Y(up)':>9}  {'Z(fwd)':>9}  {'Total':>9}  DomAxis")
print(f"  {'-' * 20}  {'-' * 9}  {'-' * 9}  {'-' * 9}  {'-' * 9}  {'-' * 8}")
for t in translation_tests:
    s = trans_stats.get(t["name"])
    if s is None:
        continue
    v = s["peak_vec"]
    total = s["peak_pos"]
    dom_idx = int(np.argmax(np.abs(v)))
    dom = AXIS_LABELS[dom_idx]
    print(
        f"  {t['name']:<20}  {v[0] * 100:>+8.2f}cm  {v[1] * 100:>+8.2f}cm  "
        f"{v[2] * 100:>+8.2f}cm  {total * 100:>8.2f}cm  {dom}"
    )

sep("7. DEPTH QUALITY ACROSS ALL TESTS")
print(f"  {'Test':<20} {'MeanValid%':>10} {'MinValid%':>10} {'MeanDepth':>10} {'MeanStd':>8}")
print(f"  {'-' * 20} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 8}")
for t in data["tests"]:
    frames = t["frames"]
    if not frames:
        continue
    d_fracs = [f["d_frac"] for f in frames]
    d_means = [f["d_mean"] for f in frames if f["d_mean"] > 0]
    d_stds = [f["d_std"] for f in frames if f["d_std"] > 0]
    print(
        f"  {t['name']:<20} {np.mean(d_fracs) * 100:>9.1f}% {np.min(d_fracs) * 100:>9.1f}% "
        f"{np.mean(d_means) if d_means else 0:>9.3f}m {np.mean(d_stds) if d_stds else 0:>7.3f}m"
    )

sep("8. FEATURE & TRACKING QUALITY")
print(f"  {'Test':<20} {'MeanFeat':>9} {'MinFeat':>8} {'MeanTrack':>10} {'TrackRate':>10} {'MeanFlow':>9}")
print(f"  {'-' * 20} {'-' * 9} {'-' * 8} {'-' * 10} {'-' * 10} {'-' * 9}")
for t in data["tests"]:
    frames = t["frames"]
    if not frames:
        continue
    feats = [f["feat"] for f in frames]
    tracked = [f["tracked"] for f in frames]
    flows = [f["flow"] for f in frames if f["flow"] > 0]
    track_rate = np.mean(tracked) / max(1.0, np.mean(feats)) * 100 if np.mean(feats) > 0 else 0
    print(
        f"  {t['name']:<20} {np.mean(feats):>8.0f} {np.min(feats):>8d} {np.mean(tracked):>9.0f} "
        f"{track_rate:>9.0f}% {np.mean(flows) if flows else 0:>8.1f}px"
    )

sep("9. VO CONFIDENCE CALIBRATION")
print("  Is confidence correlated with actual VO error?\n")
for t in data["tests"]:
    frames = t["frames"]
    valid = [f for f in frames if f["vo_ok"]]
    if len(valid) < 10:
        continue
    confs = [f["conf"] for f in valid]
    trans = [f["step_t_norm"] for f in valid]
    r = pearson(confs, trans)
    high_conf = [f for f in valid if f["conf"] > 0.6]
    low_conf  = [f for f in valid if f["conf"] < 0.4]
    high_t = np.mean([f["step_t_norm"] for f in high_conf]) * 1000 if high_conf else 0
    low_t  = np.mean([f["step_t_norm"] for f in low_conf])  * 1000 if low_conf  else 0
    print(
        f"  {t['name']:<22}: r={r:+.3f}  high_conf_avg={high_t:.2f}mm  low_conf_avg={low_t:.2f}mm"
    )
    if abs(r) < 0.15:
        print("    → Confidence does NOT predict error. Scoring may be miscalibrated.")
    elif r < -0.3:
        print("    → Higher confidence = less error. Confidence is useful signal.")

sep("10. CORRELATION ANALYSIS — WHAT DRIVES SPURIOUS TRANSLATION?")
print("  Pearson correlations between per-frame step_t_norm and other metrics.\n")

all_moving_frames = []
for t in rotation_tests:
    all_moving_frames.extend([f for f in t["frames"] if f["vo_ok"] and f["step_r_deg"] > 0.5])

if len(all_moving_frames) >= 10:
    trans = [f["step_t_norm"] for f in all_moving_frames]
    correlations = [
        ("rotation speed (step_r_deg)",  [f["step_r_deg"]  for f in all_moving_frames]),
        ("confidence",                   [f["conf"]        for f in all_moving_frames]),
        ("depth valid %",                [f["d_frac"]      for f in all_moving_frames]),
        ("depth mean",                   [f["d_mean"]      for f in all_moving_frames]),
        ("depth std",                    [f["d_std"]       for f in all_moving_frames]),
        ("feature count",                [f["feat"]        for f in all_moving_frames]),
        ("tracked count",                [f["tracked"]     for f in all_moving_frames]),
        ("optical flow (px)",            [f["flow"]        for f in all_moving_frames]),
        ("gyro speed (dps)",             [f.get("gyro_dps", 0) for f in all_moving_frames]),
        ("accel deviation (m/s²)",       [f.get("accel_dev", 0) for f in all_moving_frames]),
    ]
    print(f"  {'Metric':<32} {'r':>7}  Interpretation")
    print(f"  {'-' * 32} {'-' * 7}  {'-' * 30}")
    for name, vals in correlations:
        r = pearson(trans, vals)
        if abs(r) > 0.5:
            interp = "STRONG driver of translation error"
        elif abs(r) > 0.3:
            interp = "Moderate driver"
        elif abs(r) > 0.15:
            interp = "Weak driver"
        else:
            interp = "No significant effect"
        print(f"  {name:<32} {r:>+6.3f}  {interp}")
else:
    print("  Not enough rotation frames for correlation analysis.")

sep("11. ROTATION SPEED vs SPURIOUS TRANSLATION")
dp_m = meta.get("depth_proc", {})
temporal_active = isinstance(dp_m.get("temporal_alpha"), (int, float)) and dp_m["temporal_alpha"] < 1.0
rs_temporal = meta.get("rs_filters", {}).get("temporal")
print(f"  DepthProc temporal blending: {'alpha=' + str(dp_m['temporal_alpha']) if temporal_active else 'DISABLED'}")
if rs_temporal:
    print(f"  RealSense temporal filter: alpha={rs_temporal.get('smooth_alpha')}  delta={rs_temporal.get('smooth_delta')}mm")
print()
if all_moving_frames:
    fast  = [f for f in all_moving_frames if f["step_r_deg"] > 2.0]
    slow  = [f for f in all_moving_frames if 0.5 < f["step_r_deg"] < 1.5]
    fast_t = np.mean([f["step_t_norm"] for f in fast]) * 1000 if fast else 0
    slow_t = np.mean([f["step_t_norm"] for f in slow]) * 1000 if slow else 0
    ratio  = fast_t / max(slow_t, 0.001)
    print(f"  Slow rotation (<1.5°/frame): {slow_t:.2f}mm avg spurious t  (n={len(slow)})")
    print(f"  Fast rotation (>2.0°/frame): {fast_t:.2f}mm avg spurious t  (n={len(fast)})")
    print(f"  Ratio: {ratio:.1f}x")
    if ratio > 2.0:
        print("  → STRONG speed dependence. Depth mixing viewpoints during motion.")
    elif ratio > 1.3:
        print("  → Moderate speed dependence.")
    else:
        print("  → Minimal speed dependence. Depth filtering handling motion well.")

sep("12. ROOT CAUSE DIAGNOSIS")
issues = []
recommendations = []

if "static" in tests_by_name:
    st_frames = tests_by_name["static"]["frames"]
    static_max_drift = max(np.linalg.norm(f["pos"]) for f in st_frames) if st_frames else 0
    if static_max_drift > 0.010:
        issues.append(f"Static drift: {static_max_drift * 1000:.1f}mm even with no motion.")
    dtn = tests_by_name["static"].get("depth_temporal_noise", {})
    if dtn.get("std_mean_mm", 0) > 3.0:
        issues.append(f"Depth noise: {dtn['std_mean_mm']:.1f}mm mean std.")
        recommendations.append("Adjust RealSense spatial/temporal filter parameters.")

if all_mm_per_deg:
    avg_ratio = np.mean(all_mm_per_deg)
    if avg_ratio > 2.0:
        issues.append(f"Rotation-translation coupling: {avg_ratio:.1f}mm/deg spurious translation.")
    if avg_ratio > 5.0:
        recommendations.append("VO cannot separate rotation from translation — depth noise dominates.")

if all_moving_frames:
    r_speed = pearson(
        [f["step_r_deg"] for f in all_moving_frames],
        [f["step_t_norm"] for f in all_moving_frames],
    )
    if r_speed > 0.3:
        issues.append(f"Translation error correlates with rotation speed (r={r_speed:.2f}).")

    for t in rotation_tests:
        moving = [f for f in t["frames"] if f["vo_ok"] and f["step_r_deg"] > 0.5]
        if len(moving) < 5:
            continue
        step_ts = np.array([f["step_t"] for f in moving])
        norms = np.linalg.norm(step_ts, axis=1, keepdims=True)
        dirs = step_ts / np.maximum(norms, 1e-10)
        consistency = float(np.linalg.norm(dirs.mean(axis=0)))
        if consistency > 0.5:
            dom = AXIS_LABELS[int(np.argmax(np.abs(dirs.mean(axis=0))))]
            issues.append(f"{t['name']}: systematic spurious translation bias in {dom} (consistency={consistency:.2f}).")

for pair in ROTATION_PAIRS:
    a_name, b_name, label = pair[0], pair[1], pair[2]
    sa = rot_stats.get(a_name)
    sb = rot_stats.get(b_name)
    if sa and sb and sa["max_rot"] > 1.0 and sb["max_rot"] > 1.0:
        mmpd_a = sa["peak_pos"] * 1000 / sa["max_rot"]
        mmpd_b = sb["peak_pos"] * 1000 / sb["max_rot"]
        ratio = max(mmpd_a, mmpd_b) / max(min(mmpd_a, mmpd_b), 0.001)
        if ratio > 2.0:
            issues.append(f"{label} rotation asymmetry: {mmpd_a:.1f} vs {mmpd_b:.1f} mm/deg ({ratio:.1f}x ratio).")

for t in translation_tests:
    s = trans_stats.get(t["name"])
    if s is None:
        continue
    if s["vo_pct"] < 70:
        issues.append(f"{t['name']}: VO success only {s['vo_pct']:.0f}% during translation.")
        recommendations.append(f"{t['name']}: VO losing track. Check max_step_translation and confidence threshold.")
    if s["peak_pos"] < 0.02:
        issues.append(f"{t['name']}: peak only {s['peak_pos'] * 100:.1f}cm — VO not tracking motion.")
        recommendations.append(f"{t['name']}: VO not responding to translation. Check max_step and fail_streak reset.")
    if s["return_err"] > 0.05:
        issues.append(f"{t['name']}: return error {s['return_err'] * 100:.1f}cm — significant drift accumulation.")

for pair in TRANSLATION_PAIRS:
    a_name, b_name, label = pair[0], pair[1], pair[2]
    sa = trans_stats.get(a_name)
    sb = trans_stats.get(b_name)
    if sa and sb:
        ratio = max(sa["peak_pos"], sb["peak_pos"]) / max(min(sa["peak_pos"], sb["peak_pos"]), 0.001)
        if ratio > 2.0:
            issues.append(
                f"{label} translation asymmetry: {sa['peak_pos'] * 100:.1f}cm vs "
                f"{sb['peak_pos'] * 100:.1f}cm ({ratio:.1f}x ratio). VO has directional bias."
            )

for t in data["tests"]:
    frames = t["frames"]
    if not frames:
        continue
    n_ok = sum(1 for f in frames if f["vo_ok"])
    if n_ok / max(1, len(frames)) < 0.7:
        issues.append(f"{t['name']}: VO success only {100 * n_ok / len(frames):.0f}%.")
    feats = [f["feat"] for f in frames]
    if np.mean(feats) < 50:
        issues.append(f"{t['name']}: very few features ({np.mean(feats):.0f} avg). Textureless scene?")
        recommendations.append("Point camera at a textured scene.")

print("\n  ISSUES FOUND:")
if issues:
    for i, issue in enumerate(issues):
        print(f"    {i + 1}. {issue}")
else:
    print("    No significant issues detected.")

print("\n  RECOMMENDATIONS:")
if recommendations:
    for i, rec in enumerate(recommendations):
        print(f"    {i + 1}. {rec}")
else:
    print("    None — system appears healthy.")

sep("13. QUICK REFERENCE — KEY NUMBERS")
print()
if "static" in tests_by_name:
    st_f = tests_by_name["static"]["frames"]
    if st_f:
        pos = np.array([f["pos"] for f in st_f])
        print(f"  Static max drift:        {np.linalg.norm(pos, axis=1).max() * 1000:.2f} mm")
        dtn = tests_by_name["static"].get("depth_temporal_noise", {})
        if dtn:
            print(f"  Depth temporal noise:    {dtn.get('std_mean_mm', 0):.2f} mm mean std")

if all_mm_per_deg:
    print(f"  Avg spurious t/rotation: {np.mean(all_mm_per_deg):.2f} mm/deg")

if trans_stats:
    peaks = [s["peak_pos"] for s in trans_stats.values()]
    print(f"  Mean translation peak:   {np.mean(peaks) * 100:.1f} cm  (expected ~10cm)")
    print(f"  VO translation scale:    {np.mean(peaks) / 0.10:.2f}x")

print()
for t in data["tests"]:
    frames = t["frames"]
    if frames:
        n_ok = sum(1 for f in frames if f["vo_ok"])
        confs = [f["conf"] for f in frames]
        tag = f"[{test_type(t)[:3]}]"
        print(
            f"  {tag} {t['name']:<22} VO={100 * n_ok / len(frames):.0f}%  "
            f"conf={np.mean(confs):.3f}  frames={len(frames)}"
        )

sep()
print("  Analysis complete.\n")
