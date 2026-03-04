import time

import cv2
import numpy as np

from camera_thread import RealSenseThread
from depth_processor import DepthProcessor

CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30

WARMUP_SECONDS = 2.0
BASELINE_SECONDS = 3.0
PRINT_HZ = 5.0

TRANSLATION_THRESHOLD_M = 0.02
LATCH_FRAMES = 3
MOVING_LATCH_FRAMES = 2
MOVING_FLOW_THRESHOLD_PX = 0.8

MAX_FEATURES = 400
FLOW_WINDOW = 21
MIN_TRACKED = 30
DEPTH_MIN = 0.3
DEPTH_MAX = 4.0


def detect_features(gray):
    pts = cv2.goodFeaturesToTrack(
        gray, maxCorners=MAX_FEATURES, qualityLevel=0.01, minDistance=10, blockSize=7
    )
    return pts if pts is not None else np.empty((0, 1, 2), dtype=np.float32)


def track_translation(gray_ref, depth_ref, gray_curr, depth_curr, pts_ref, K):
    if pts_ref is None or len(pts_ref) == 0:
        return None, 0

    pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
        gray_ref,
        gray_curr,
        pts_ref,
        None,
        winSize=(FLOW_WINDOW, FLOW_WINDOW),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if status is None:
        return None, 0

    good = status.ravel() == 1
    if good.sum() < MIN_TRACKED:
        return None, 0

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    h, w = depth_ref.shape
    disps = []

    for (xr, yr), (xc, yc) in zip(pts_ref[good].reshape(-1, 2), pts_curr[good].reshape(-1, 2)):
        ixr, iyr = int(round(xr)), int(round(yr))
        ixc, iyc = int(round(xc)), int(round(yc))
        if not (0 <= iyr < h and 0 <= ixr < w and 0 <= iyc < h and 0 <= ixc < w):
            continue
        zr = float(depth_ref[iyr, ixr])
        zc = float(depth_curr[iyc, ixc])
        if not (DEPTH_MIN <= zr <= DEPTH_MAX and DEPTH_MIN <= zc <= DEPTH_MAX):
            continue
        p_ref = np.array([(xr - cx) * zr / fx, (yr - cy) * zr / fy, zr])
        p_cur = np.array([(xc - cx) * zc / fx, (yc - cy) * zc / fy, zc])
        disps.append(p_cur - p_ref)

    if len(disps) < MIN_TRACKED // 2:
        return None, 0

    return np.median(np.array(disps), axis=0), len(disps)


def estimate_flow_px(gray_prev, gray_curr):
    pts_prev = cv2.goodFeaturesToTrack(
        gray_prev, maxCorners=MAX_FEATURES // 2, qualityLevel=0.01, minDistance=12, blockSize=7
    )
    if pts_prev is None or len(pts_prev) < 20:
        return float("nan"), 0
    pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
        gray_prev,
        gray_curr,
        pts_prev,
        None,
        winSize=(FLOW_WINDOW, FLOW_WINDOW),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if status is None:
        return float("nan"), 0
    good = status.ravel() == 1
    if good.sum() < 15:
        return float("nan"), int(good.sum())
    dxy = pts_curr[good].reshape(-1, 2) - pts_prev[good].reshape(-1, 2)
    disp = np.linalg.norm(dxy, axis=1)
    return float(np.median(disp)), int(good.sum())


def main():
    cam = RealSenseThread(width=CAM_WIDTH, height=CAM_HEIGHT, fps=CAM_FPS)

    try:
        print("Starting camera...")
        cam.start()
        time.sleep(0.5)

        intr = cam.color_intrinsics
        K = np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]], dtype=np.float64)
        depth_proc = DepthProcessor(depth_scale=cam.depth_scale)

        print(f"Warming up ({WARMUP_SECONDS:.0f}s)...")
        time.sleep(WARMUP_SECONDS)

        print(f"Collecting baseline ({BASELINE_SECONDS:.0f}s). Keep still.")
        ref_gray = None
        ref_depth = None
        ref_pts = None
        last_cam_t = 0.0

        baseline_end = time.monotonic() + BASELINE_SECONDS
        while time.monotonic() < baseline_end:
            s = cam.get_latest()
            if s is not None:
                t_cam, color, depth_raw = s
                if t_cam > last_cam_t:
                    last_cam_t = t_cam
                    ref_depth = depth_proc.process(depth_raw)
                    ref_gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
                    ref_pts = detect_features(ref_gray)
            time.sleep(0.01)

        if ref_gray is None:
            print("No camera frames received during baseline.")
            return

        n_pts = len(ref_pts) if ref_pts is not None else 0
        depth_valid = float((ref_depth > 0).mean())
        print(
            f"Baseline locked. ref_features={n_pts} depth_valid={depth_valid:.2f}\n"
            f"Thresholds: translation>{TRANSLATION_THRESHOLD_M:.3f}m\n"
        )

        moved_streak = 0
        max_dt = 0.0
        last_print = 0.0
        print_dt = 1.0 / max(1.0, PRINT_HZ)
        frame_count = 0
        last_cam_t_main = last_cam_t
        moving_streak = 0
        prev_gray_motion = None

        while True:
            s = cam.get_latest()
            if s is None:
                time.sleep(0.005)
                continue
            t_cam, color, depth_raw = s
            if t_cam <= last_cam_t_main:
                time.sleep(0.001)
                continue
            last_cam_t_main = t_cam
            frame_count += 1

            depth_m = depth_proc.process(depth_raw)
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

            translation, n_tracked = track_translation(ref_gray, ref_depth, gray, depth_m, ref_pts, K)
            dt = float(np.linalg.norm(translation)) if translation is not None else float("nan")

            flow_px, flow_tracked = estimate_flow_px(prev_gray_motion, gray) if prev_gray_motion is not None else (float("nan"), 0)
            prev_gray_motion = gray

            t_moved = (not np.isnan(dt)) and dt > TRANSLATION_THRESHOLD_M
            moved_streak = (moved_streak + 1) if t_moved else 0
            moved = moved_streak >= LATCH_FRAMES

            moving_now = (not np.isnan(flow_px)) and flow_px > MOVING_FLOW_THRESHOLD_PX
            moving_streak = (moving_streak + 1) if moving_now else 0
            moving = moving_streak >= MOVING_LATCH_FRAMES

            if dt > max_dt and not np.isnan(dt):
                max_dt = dt

            now = time.monotonic()
            if now - last_print >= print_dt:
                status = "MOVED" if moved else "STILL"
                moving_status = "MOVING" if moving else "STATIC"
                dt_str = f"{dt:.4f}m" if not np.isnan(dt) else "  ----"
                flow_str = f"{flow_px:.2f}px" if not np.isnan(flow_px) else "--.--px"
                print(
                    f"[{frame_count:5d}] {status}/{moving_status}  "
                    f"dt={dt_str} max={max_dt:.4f}m  "
                    f"tracked={n_tracked} flow={flow_str}/{flow_tracked}"
                )
                last_print = now

            time.sleep(0.001)

    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        cam.stop()
        print("Done.")


if __name__ == "__main__":
    main()
