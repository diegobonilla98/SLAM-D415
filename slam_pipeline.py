import time
import threading
from dataclasses import dataclass, field
from collections import deque

import numpy as np
import cv2

cv2.setNumThreads(4)

from depth_processor import DepthProcessor
from visual_odometry import VisualOdometry
from state_estimator import StateEstimator
from dense_mapper import DenseMapper


def _quat_from_matrix(R):
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z])


_RAD2DEG = 180.0 / np.pi


def _euler_xyz_from_matrix(R):
    sy = np.clip(R[0, 2], -1.0, 1.0)
    y = np.arcsin(sy)
    cy = np.cos(y)
    if abs(cy) > 1e-6:
        x = np.arctan2(-R[1, 2], R[2, 2])
        z = np.arctan2(-R[0, 1], R[0, 0])
    else:
        x = np.arctan2(R[2, 1], R[1, 1])
        z = 0.0
    return np.array([x * _RAD2DEG, y * _RAD2DEG, z * _RAD2DEG])


@dataclass
class SLAMResult:
    timestamp: float = 0.0
    T_WC: np.ndarray = field(default_factory=lambda: np.eye(4))
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation_matrix: np.ndarray = field(default_factory=lambda: np.eye(3))
    quaternion: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    euler_deg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    confidence: float = 0.0
    frame_points: np.ndarray = None
    frame_colors: np.ndarray = None
    fps: float = 0.0
    frame_count: int = 0


class SLAMPipeline:
    def __init__(self, cam, voxel_size=0.01, subsample_step=4, vo_scale=1.0):
        self._cam = cam

        intr = cam.color_intrinsics
        fx, fy = intr.fx, intr.fy
        cx, cy = intr.ppx, intr.ppy
        self._K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        self._fx = np.float32(fx)
        self._fy = np.float32(fy)
        self._cx = np.float32(cx)
        self._cy = np.float32(cy)

        self._depth_proc = DepthProcessor(depth_scale=cam.depth_scale)
        self._estimator = StateEstimator()
        self._mapper = DenseMapper(
            voxel_size=voxel_size,
            width=cam.width, height=cam.height,
            fx=fx, fy=fy, cx=cx, cy=cy,
        )

        self._vo_scale = float(vo_scale)
        if self._vo_scale != 1.0:
            K_vo = self._K.copy()
            K_vo[0, 0] *= vo_scale
            K_vo[1, 1] *= vo_scale
            K_vo[0, 2] *= vo_scale
            K_vo[1, 2] *= vo_scale
            self._vo_size = (int(cam.width * vo_scale), int(cam.height * vo_scale))
        else:
            K_vo = self._K
            self._vo_size = None
        self._vo = VisualOdometry(K_vo)

        step = max(1, int(subsample_step))
        ys, xs = np.mgrid[0:cam.height:step, 0:cam.width:step]
        self._sub_xs = xs.ravel().astype(np.float32)
        self._sub_ys = ys.ravel().astype(np.float32)
        self._sub_step = step

        self._result = None
        self._result_lock = threading.Lock()
        self._thread = None
        self._stop = False

    def start(self):
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=3.0)
        self._thread = None

    def _run(self):
        last_cam_t = 0.0
        frame_count = 0
        frame_times = deque(maxlen=60)
        vo_fail_streak = 0
        step_ema = 0.010
        vo_scale = self._vo_scale
        vo_size = self._vo_size
        get_latest = self._cam.get_latest
        depth_process = self._depth_proc.process
        vo_compute = self._vo.compute
        estimator = self._estimator
        mapper = self._mapper

        while not self._stop:
            cam_sample = get_latest()
            if cam_sample is None:
                time.sleep(0.005)
                continue

            t_cam, color, depth_raw = cam_sample
            if t_cam <= last_cam_t:
                time.sleep(0.001)
                continue

            depth_m = depth_process(depth_raw)

            if np.count_nonzero(depth_m) < depth_m.size * 0.1:
                last_cam_t = t_cam
                continue

            init_rt = None
            if frame_count > 0:
                prior = estimator.get_motion_prior()
                if np.linalg.norm(prior[:3, 3]) < 0.5:
                    init_rt = prior

            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

            if vo_size is not None:
                gray_vo = cv2.resize(gray, vo_size, interpolation=cv2.INTER_AREA)
                depth_vo = cv2.resize(depth_m, vo_size, interpolation=cv2.INTER_NEAREST)
            else:
                gray_vo = gray
                depth_vo = depth_m

            success, Rt, confidence = vo_compute(gray_vo, depth_vo, init_rt)

            if success and confidence > 0.15:
                step_t = float(np.linalg.norm(Rt[:3, 3]))
                if step_t > max(step_ema * 4.0, 0.040):
                    vo_fail_streak += 1
                    estimator.notify_vo_failure()
                    if vo_fail_streak >= 5:
                        self._vo.reset()
                        vo_fail_streak = 0
                else:
                    step_ema = 0.85 * step_ema + 0.15 * step_t
                    estimator.update_visual(Rt, confidence)
                    vo_fail_streak = 0
            else:
                vo_fail_streak += 1
                estimator.notify_vo_failure()
                if vo_fail_streak >= 5:
                    self._vo.reset()
                    vo_fail_streak = 0

            T_WC = estimator.get_pose()

            if success and confidence > 0.4:
                if mapper.should_integrate(T_WC, t_cam):
                    mapper.integrate(color, depth_m, T_WC, t_cam)

            frame_pts, frame_cols = self._backproject_frame(color, depth_m, T_WC)

            frame_count += 1
            last_cam_t = t_cam
            now = time.monotonic()
            frame_times.append(now)
            fps = 0.0
            if len(frame_times) >= 2:
                elapsed = frame_times[-1] - frame_times[0]
                if elapsed > 0:
                    fps = (len(frame_times) - 1) / elapsed

            R_mat = T_WC[:3, :3]
            pos = T_WC[:3, 3]
            q = _quat_from_matrix(R_mat)
            euler = _euler_xyz_from_matrix(R_mat)

            result = SLAMResult(
                timestamp=t_cam,
                T_WC=T_WC,
                position=pos,
                rotation_matrix=R_mat,
                quaternion=q,
                euler_deg=euler,
                confidence=confidence if success else 0.0,
                frame_points=frame_pts,
                frame_colors=frame_cols,
                fps=fps,
                frame_count=frame_count,
            )

            with self._result_lock:
                self._result = result

    def _backproject_frame(self, color_bgr, depth_m, T_WC):
        step = self._sub_step
        depth_sub = depth_m[::step, ::step].ravel()
        valid = depth_sub > 0
        n_valid = valid.sum()
        if n_valid < 10:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

        xs = self._sub_xs[valid]
        ys = self._sub_ys[valid]
        zv = depth_sub[valid]

        x3 = (xs - self._cx) * zv / self._fx
        y3 = (ys - self._cy) * zv / self._fy
        pts_cam = np.column_stack([x3, y3, zv])

        R = T_WC[:3, :3].astype(np.float32)
        t = T_WC[:3, 3].astype(np.float32)
        pts_world = pts_cam @ R.T + t

        color_sub = color_bgr[::step, ::step].reshape(-1, 3)[valid]
        colors_rgb = np.ascontiguousarray(color_sub[:, ::-1])

        return pts_world, colors_rgb

    def get_result(self):
        with self._result_lock:
            return self._result
