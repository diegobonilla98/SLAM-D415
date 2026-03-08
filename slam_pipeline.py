import time
import threading
from dataclasses import dataclass, field
from collections import deque

import numpy as np
import cv2

CPU_THREADS = 8
cv2.setUseOptimized(True)
cv2.setNumThreads(CPU_THREADS)
if cv2.ocl.haveOpenCL():
    cv2.ocl.setUseOpenCL(True)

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


TRACKING_INITIALIZING = "initializing"
TRACKING_IMU_ONLY = "imu_only"
TRACKING_VISUAL_INERTIAL = "visual_inertial"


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
    n_inliers: int = 0
    reproj_rmse: float = 0.0
    imu_samples_used: int = 0
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tracking_state: str = TRACKING_INITIALIZING
    pose_cov_diag: np.ndarray = field(default_factory=lambda: np.zeros(6))


class SLAMPipeline:
    def __init__(
        self,
        cam,
        T_IC=None,
        voxel_size=0.01,
        subsample_step=4,
        min_depth_m=0.25,
        max_depth_m=6.0,
        init_window_s=1.0,
        sigma_gyro=6.45e-4,
        sigma_accel=1.59e-2,
        sigma_bg=6.45e-6,
        sigma_ba=1.59e-4,
    ):
        self._cam = cam

        calib = cam.get_calibration(timeout=10.0)
        ci = calib.color_intrinsic
        cd = calib.color_distortion

        self._color_w = calib.color_width
        self._color_h = calib.color_height

        fx = ci.fx
        fy = ci.fy
        cx = ci.cx
        cy = ci.cy
        self._K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        self._fx = np.float32(fx)
        self._fy = np.float32(fy)
        self._cx = np.float32(cx)
        self._cy = np.float32(cy)

        self._depth_proc = DepthProcessor(min_depth_m=min_depth_m, max_depth_m=max_depth_m)

        self._vo = VisualOdometry(
            camera_matrix=self._K,
            min_depth=min_depth_m,
            max_depth=max_depth_m,
        )
        self._vo_K = self._vo.K.copy()
        self._vo_fx = np.float32(self._vo.fx)
        self._vo_fy = np.float32(self._vo.fy)
        self._vo_cx = np.float32(self._vo.cx)
        self._vo_cy = np.float32(self._vo.cy)

        if T_IC is None:
            T_IC = np.eye(4, dtype=np.float64)
        self._estimator = StateEstimator(
            T_IC=T_IC,
            sigma_gyro=sigma_gyro,
            sigma_accel=sigma_accel,
            sigma_bg=sigma_bg,
            sigma_ba=sigma_ba,
            init_window_s=init_window_s,
        )

        self._mapper = DenseMapper(
            voxel_size=voxel_size,
            depth_min=min_depth_m,
            depth_max=max_depth_m,
            width=self._color_w,
            height=self._color_h,
            fx=fx, fy=fy, cx=cx, cy=cy,
        )

        step = max(1, int(subsample_step))
        ys, xs = np.mgrid[0:self._color_h:step, 0:self._color_w:step]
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
        t_prev_us = 0
        frame_count = 0
        frame_times = deque(maxlen=60)
        init_imu_buffer = deque()
        estimator = self._estimator
        depth_process = self._depth_proc.process
        vo_compute = self._vo.compute
        mapper = self._mapper
        frames_since_visual = 0

        while not self._stop:
            rgbd = self._cam.pop_next_rgbd()
            if rgbd is None:
                time.sleep(0.002)
                continue

            t_k_us = rgbd.t_us

            if t_prev_us == 0:
                imu_chunk = self._cam.get_all_imu_up_to(t_k_us)
            else:
                imu_chunk = self._cam.get_imu_between(t_prev_us, t_k_us)

            n_imu = len(imu_chunk)

            if not estimator.is_initialized():
                for sample in imu_chunk:
                    init_imu_buffer.append(sample)

                if len(init_imu_buffer) > 0:
                    t_min_us = init_imu_buffer[0].t_us
                    t_max_us = init_imu_buffer[-1].t_us
                    target_window_us = int(estimator.init_window_s * 1e6)
                    while len(init_imu_buffer) > 0 and (t_max_us - init_imu_buffer[0].t_us) > target_window_us:
                        init_imu_buffer.popleft()

                if len(init_imu_buffer) >= 20:
                    ok = estimator.initialize_from_imu_window(list(init_imu_buffer))
                    if ok:
                        init_imu_buffer.clear()
                        t_prev_us = t_k_us
                        continue
                t_prev_us = t_k_us

                empty_result = SLAMResult(
                    timestamp=t_k_us * 1e-6,
                    frame_count=frame_count,
                    tracking_state=TRACKING_INITIALIZING,
                    imu_samples_used=len(init_imu_buffer),
                )
                with self._result_lock:
                    self._result = empty_result
                frame_count += 1
                continue

            have_visual_anchor = estimator.get_visual_update_count() > 0

            if have_visual_anchor:
                estimator.propagate(imu_chunk)

            T_WC_pred = estimator.get_camera_pose()

            depth_m, valid_mask, w_z = depth_process(rgbd.depth_u16, rgbd.depth_scale)

            if np.count_nonzero(depth_m) < depth_m.size * 0.05:
                frames_since_visual += 1
                t_prev_us = t_k_us
                T_WC = estimator.get_camera_pose() if have_visual_anchor else np.eye(4, dtype=np.float64)
                frame_pts, frame_cols = self._backproject_frame(rgbd.color_bgr, depth_m, T_WC)
                self._publish_result(
                    t_k_us, T_WC, 0.0, frame_pts, frame_cols,
                    frame_count, frame_times, n_imu, 0, 0.0,
                    TRACKING_IMU_ONLY if have_visual_anchor else TRACKING_INITIALIZING,
                    frames_since_visual,
                )
                frame_count += 1
                continue

            if frames_since_visual >= 15:
                self._vo.reset()
                frames_since_visual = 0

            color_bgr = rgbd.color_bgr
            gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
            gray = self._vo.undistort(gray)
            depth_vo = self._vo.remap_depth(depth_m)

            vo_result = vo_compute(gray, depth_vo, T_WC_pred=T_WC_pred)

            tracking_state = TRACKING_IMU_ONLY if have_visual_anchor else TRACKING_INITIALIZING
            if vo_result.success and vo_result.n_inliers >= 15 and (vo_result.confidence > 0.05 or not have_visual_anchor):
                estimator.update_visual(vo_result)
                tracking_state = TRACKING_VISUAL_INERTIAL
                frames_since_visual = 0
            else:
                frames_since_visual += 1

            T_WC = estimator.get_camera_pose()
            confidence = vo_result.confidence if vo_result.success else 0.0

            if vo_result.success and confidence > 0.3 and frames_since_visual == 0:
                t_s = t_k_us * 1e-6
                if mapper.should_integrate(T_WC, t_s):
                    mapper.integrate(color_bgr, depth_m, T_WC, t_s)

            frame_pts, frame_cols = self._backproject_frame(color_bgr, depth_m, T_WC)

            self._publish_result(
                t_k_us, T_WC, confidence, frame_pts, frame_cols,
                frame_count, frame_times, n_imu,
                vo_result.n_inliers, vo_result.reproj_rmse,
                tracking_state, frames_since_visual,
            )

            frame_count += 1
            t_prev_us = t_k_us

    def _publish_result(
        self, t_k_us, T_WC, confidence, frame_pts, frame_cols,
        frame_count, frame_times, n_imu, n_inliers, reproj_rmse,
        tracking_state, frames_since_visual,
    ):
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

        b_g, b_a = self._estimator.get_biases()
        vel = self._estimator.get_velocity()
        cov = self._estimator.get_pose_covariance()

        result = SLAMResult(
            timestamp=t_k_us * 1e-6,
            T_WC=T_WC,
            position=pos,
            rotation_matrix=R_mat,
            quaternion=q,
            euler_deg=euler,
            confidence=confidence,
            frame_points=frame_pts,
            frame_colors=frame_cols,
            fps=fps,
            frame_count=frame_count,
            n_inliers=n_inliers,
            reproj_rmse=reproj_rmse,
            imu_samples_used=n_imu,
            gyro_bias=b_g,
            accel_bias=b_a,
            velocity=vel,
            tracking_state=tracking_state,
            pose_cov_diag=cov,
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
