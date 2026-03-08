import cv2
import numpy as np
from dataclasses import dataclass, field

from so3_utils import so3_log, so3_exp, rigid_inv, _EYE4


@dataclass
class VOResult:
    success: bool = False
    T_WC: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    reproj_rmse: float = 0.0
    track_count: int = 0
    used_keyframe: bool = False
    used_prev_fallback: bool = False
    motion_prior_error_rot: float = 0.0
    motion_prior_error_trans: float = 0.0
    R_meas: np.ndarray = field(default_factory=lambda: np.full(6, 1.0, dtype=np.float64))
    confidence: float = 0.0


class VisualOdometry:
    def __init__(
        self,
        camera_matrix,
        dist_coeffs=None,
        vo_image_size=None,
        min_depth=0.25,
        max_depth=6.0,
        max_features=400,
        min_inliers=20,
        kf_min_tracked=50,
        kf_max_frames=30,
        kf_max_translation=0.3,
        kf_max_rotation_deg=20.0,
        reprojection_error=3.0,
        ransac_iters=300,
        grid_x=8,
        grid_y=6,
        sigma_r0=0.01,
        sigma_t0=0.01,
        tau_rmse=2.0,
        imu_rot_gate_sigma=0.15,
        imu_trans_gate_sigma=0.3,
    ):
        self.K_orig = camera_matrix.astype(np.float64)
        self.dist_coeffs = dist_coeffs if dist_coeffs is not None else np.zeros(5, dtype=np.float64)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.max_features = int(max_features)
        self.min_inliers = int(min_inliers)
        self.kf_min_tracked = int(kf_min_tracked)
        self.kf_max_frames = int(kf_max_frames)
        self.kf_max_translation = float(kf_max_translation)
        self.kf_max_rotation = float(np.radians(kf_max_rotation_deg))
        self.reprojection_error = float(reprojection_error)
        self.ransac_iters = int(ransac_iters)
        self.grid_x = int(grid_x)
        self.grid_y = int(grid_y)
        self.sigma_r0 = float(sigma_r0)
        self.sigma_t0 = float(sigma_t0)
        self.tau_rmse = float(tau_rmse)
        self.imu_rot_gate_sigma = float(imu_rot_gate_sigma)
        self.imu_trans_gate_sigma = float(imu_trans_gate_sigma)

        self._undist_maps = None
        self.K = self.K_orig.copy()
        self._vo_size = None
        if vo_image_size is not None and np.any(np.abs(self.dist_coeffs) > 1e-8):
            w, h = vo_image_size
            new_K, roi = cv2.getOptimalNewCameraMatrix(self.K_orig, self.dist_coeffs, (w, h), 0.0)
            self._undist_maps = cv2.initUndistortRectifyMap(
                self.K_orig, self.dist_coeffs, None, new_K, (w, h), cv2.CV_16SC2,
            )
            self.K = new_K.astype(np.float64)
            self.dist_coeffs = np.zeros(5, dtype=np.float64)
            self._vo_size = (w, h)

        self.fx = self.K[0, 0]
        self.fy = self.K[1, 1]
        self.cx = self.K[0, 2]
        self.cy = self.K[1, 2]

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self._lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        self._kf_gray = None
        self._kf_pts_2d = None
        self._kf_pts_3d = None
        self._kf_T_WK = _EYE4.copy()

        self._prev_gray = None
        self._prev_pts_2d = None
        self._prev_pts_3d = None
        self._prev_T_WC = _EYE4.copy()

        self._T_WC = _EYE4.copy()
        self._frames_since_kf = 0
        self._initialized = False

    def reset(self):
        self._kf_gray = None
        self._kf_pts_2d = None
        self._kf_pts_3d = None
        self._kf_T_WK = _EYE4.copy()
        self._prev_gray = None
        self._prev_pts_2d = None
        self._prev_pts_3d = None
        self._prev_T_WC = _EYE4.copy()
        self._T_WC = _EYE4.copy()
        self._frames_since_kf = 0
        self._initialized = False

    def undistort(self, img):
        if self._undist_maps is not None:
            return cv2.remap(img, self._undist_maps[0], self._undist_maps[1], cv2.INTER_LINEAR)
        return img

    def remap_depth(self, depth_m):
        if self._undist_maps is not None:
            return cv2.remap(depth_m, self._undist_maps[0], self._undist_maps[1], cv2.INTER_NEAREST)
        return depth_m

    def compute(self, gray_u8, depth_m, T_WC_pred=None, rot_prior=None, trans_prior=None):
        gray_eq = self._clahe.apply(gray_u8)

        if not self._initialized:
            pts_2d, pts_3d = self._detect_and_backproject(gray_eq, depth_m)
            if len(pts_3d) < self.min_inliers:
                return VOResult(success=False, T_WC=self._T_WC.copy())

            init_pose = T_WC_pred.copy() if T_WC_pred is not None else _EYE4.copy()

            self._kf_gray = gray_eq.copy()
            self._kf_pts_2d = pts_2d
            self._kf_pts_3d = pts_3d
            self._kf_T_WK = init_pose

            self._prev_gray = gray_eq.copy()
            self._prev_pts_2d = pts_2d.copy()
            self._prev_pts_3d = pts_3d.copy()
            self._prev_T_WC = init_pose.copy()

            self._T_WC = init_pose.copy()
            self._frames_since_kf = 0
            self._initialized = True
            return VOResult(
                success=True,
                T_WC=self._T_WC.copy(),
                n_inliers=len(pts_3d),
                inlier_ratio=1.0,
                track_count=len(pts_3d),
                used_keyframe=True,
                confidence=1.0,
                R_meas=np.full(6, self.sigma_r0 ** 2, dtype=np.float64),
            )

        R_pred_delta = None
        if T_WC_pred is not None and self._prev_T_WC is not None:
            R_prev = self._prev_T_WC[:3, :3]
            R_curr_pred = T_WC_pred[:3, :3]
            R_pred_delta = R_prev.T @ R_curr_pred

        result = VOResult()
        success = False
        T_WC_new = None
        n_inliers_final = 0
        inlier_ratio_final = 0.0
        rmse_final = 999.0
        used_fallback = False
        track_count = 0

        good_mask, curr_pts = self._track_lk(
            self._kf_gray, gray_eq, self._kf_pts_2d, self._kf_pts_3d, R_pred_delta,
        )
        track_count = int(good_mask.sum())
        if track_count >= self.min_inliers:
            kf_3d = self._kf_pts_3d[good_mask]
            ok, T_CK, n_inliers, inlier_ratio, rmse = self._solve_pnp(kf_3d, curr_pts)
            if ok and n_inliers >= self.min_inliers:
                T_WC_new = self._kf_T_WK @ rigid_inv(T_CK)
                n_inliers_final = n_inliers
                inlier_ratio_final = inlier_ratio
                rmse_final = rmse
                success = True

        if not success and self._prev_gray is not None and self._prev_pts_2d is not None:
            good_ff, curr_pts_ff = self._track_lk(
                self._prev_gray, gray_eq, self._prev_pts_2d, self._prev_pts_3d, R_pred_delta,
            )
            tc = int(good_ff.sum())
            if tc >= self.min_inliers:
                prev_3d = self._prev_pts_3d[good_ff]
                ok, T_CP, n_inliers, inlier_ratio, rmse = self._solve_pnp(prev_3d, curr_pts_ff)
                if ok and n_inliers >= self.min_inliers:
                    T_WC_new = self._prev_T_WC @ rigid_inv(T_CP)
                    n_inliers_final = n_inliers
                    inlier_ratio_final = inlier_ratio * 0.8
                    rmse_final = rmse
                    track_count = tc
                    success = True
                    used_fallback = True

        prior_err_rot = 0.0
        prior_err_trans = 0.0
        s_imu = 1.0
        if success and T_WC_pred is not None:
            R_vo = T_WC_new[:3, :3]
            R_pred = T_WC_pred[:3, :3]
            phi = so3_log(R_pred.T @ R_vo)
            dp = T_WC_new[:3, 3] - T_WC_pred[:3, 3]
            prior_err_rot = float(np.linalg.norm(phi))
            prior_err_trans = float(np.linalg.norm(dp))

            sig_r = self.imu_rot_gate_sigma
            sig_t = self.imu_trans_gate_sigma
            s_imu = float(
                np.exp(-0.5 * (prior_err_rot / sig_r) ** 2) *
                np.exp(-0.5 * (prior_err_trans / sig_t) ** 2)
            )

        confidence = 0.0
        if success:
            confidence = float(np.clip(
                inlier_ratio_final * np.exp(-rmse_final / self.tau_rmse),
                0.0, 1.0,
            ))

        meas_sigma_r = self.sigma_r0 * (1.0 + rmse_final) / max(1.0, np.sqrt(n_inliers_final))
        meas_sigma_t = self.sigma_t0 * (1.0 + rmse_final) / max(1.0, np.sqrt(n_inliers_final))
        R_meas = np.array([
            meas_sigma_r ** 2, meas_sigma_r ** 2, meas_sigma_r ** 2,
            meas_sigma_t ** 2, meas_sigma_t ** 2, meas_sigma_t ** 2,
        ], dtype=np.float64)

        if success:
            self._T_WC = T_WC_new

        prev_pts_2d, prev_pts_3d = self._detect_and_backproject(gray_eq, depth_m)
        self._prev_gray = gray_eq.copy()
        self._prev_pts_2d = prev_pts_2d
        self._prev_pts_3d = prev_pts_3d
        self._prev_T_WC = self._T_WC.copy()
        self._frames_since_kf += 1

        if success:
            need_kf = used_fallback or self._need_new_keyframe(n_inliers_final, T_WC_new)
            if need_kf and len(prev_pts_3d) >= self.min_inliers:
                self._kf_gray = gray_eq.copy()
                self._kf_pts_2d = prev_pts_2d.copy()
                self._kf_pts_3d = prev_pts_3d.copy()
                self._kf_T_WK = self._T_WC.copy()
                self._frames_since_kf = 0
        else:
            if len(prev_pts_3d) >= self.min_inliers:
                self._kf_gray = gray_eq.copy()
                self._kf_pts_2d = prev_pts_2d.copy()
                self._kf_pts_3d = prev_pts_3d.copy()
                self._kf_T_WK = self._T_WC.copy()
                self._frames_since_kf = 0

        result.success = success
        result.T_WC = self._T_WC.copy()
        result.n_inliers = n_inliers_final
        result.inlier_ratio = inlier_ratio_final
        result.reproj_rmse = rmse_final if success else 0.0
        result.track_count = track_count
        result.used_keyframe = not used_fallback
        result.used_prev_fallback = used_fallback
        result.motion_prior_error_rot = prior_err_rot
        result.motion_prior_error_trans = prior_err_trans
        result.R_meas = R_meas
        result.confidence = confidence
        return result

    def _detect_and_backproject(self, gray, depth_m):
        h, w = gray.shape[:2]
        cell_w = w // self.grid_x
        cell_h = h // self.grid_y
        max_per_cell = max(1, self.max_features // (self.grid_x * self.grid_y))

        all_pts = []
        for gy in range(self.grid_y):
            for gx in range(self.grid_x):
                y0 = gy * cell_h
                x0 = gx * cell_w
                y1 = min(y0 + cell_h, h)
                x1 = min(x0 + cell_w, w)
                cell = gray[y0:y1, x0:x1]
                pts = cv2.goodFeaturesToTrack(cell, max_per_cell, qualityLevel=0.01, minDistance=10, blockSize=7)
                if pts is not None and len(pts) > 0:
                    pts = pts.reshape(-1, 2)
                    pts[:, 0] += x0
                    pts[:, 1] += y0
                    all_pts.append(pts)

        if len(all_pts) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.float64)

        pts_2d = np.concatenate(all_pts, axis=0).astype(np.float32)
        if len(pts_2d) > self.max_features:
            idx = np.random.choice(len(pts_2d), self.max_features, replace=False)
            pts_2d = pts_2d[idx]

        ui = np.clip(np.round(pts_2d[:, 0]).astype(np.intp), 0, depth_m.shape[1] - 1)
        vi = np.clip(np.round(pts_2d[:, 1]).astype(np.intp), 0, depth_m.shape[0] - 1)
        z = depth_m[vi, ui].astype(np.float64)

        valid = (z > self.min_depth) & (z < self.max_depth)
        pts_2d = pts_2d[valid]
        z = z[valid]

        x = (pts_2d[:, 0].astype(np.float64) - self.cx) * z / self.fx
        y = (pts_2d[:, 1].astype(np.float64) - self.cy) * z / self.fy
        pts_3d = np.column_stack([x, y, z])

        return pts_2d, pts_3d

    def _track_lk(self, prev_gray, curr_gray, prev_pts, prev_pts_3d=None, R_pred_delta=None):
        n = len(prev_pts)
        if n < 5:
            return np.zeros(0, dtype=bool), np.zeros((0, 2), dtype=np.float32)

        prev_pts_cv = prev_pts.reshape(-1, 1, 2).astype(np.float32)

        init_pts = None
        lk_flags = 0
        if R_pred_delta is not None and prev_pts_3d is not None and len(prev_pts_3d) == n:
            pts_3d_pred = (prev_pts_3d @ R_pred_delta.T)
            z_pred = pts_3d_pred[:, 2]
            valid_z = z_pred > 0.01
            u_pred = (pts_3d_pred[:, 0] * self.fx / np.where(valid_z, z_pred, 1.0)) + self.cx
            v_pred = (pts_3d_pred[:, 1] * self.fy / np.where(valid_z, z_pred, 1.0)) + self.cy
            init_pts = np.column_stack([u_pred, v_pred]).reshape(-1, 1, 2).astype(np.float32)
            lk_flags = cv2.OPTFLOW_USE_INITIAL_FLOW

        fwd, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, prev_pts_cv, init_pts, flags=lk_flags, **self._lk_params,
        )
        back, st_back, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, prev_gray, fwd, None, **self._lk_params,
        )

        fwd = fwd.reshape(-1, 2)
        back = back.reshape(-1, 2)
        fb_err = np.linalg.norm(prev_pts.astype(np.float32) - back, axis=1)

        h, w = curr_gray.shape[:2]
        in_bounds = (
            (fwd[:, 0] >= 2) & (fwd[:, 0] < w - 2) &
            (fwd[:, 1] >= 2) & (fwd[:, 1] < h - 2)
        )

        good = (
            (st_fwd.ravel() == 1) & (st_back.ravel() == 1) &
            (fb_err < 1.5) & in_bounds
        )

        if R_pred_delta is not None and init_pts is not None:
            predicted_flat = init_pts.reshape(-1, 2)
            displacement = np.linalg.norm(fwd - predicted_flat, axis=1)
            good &= displacement < 50.0

        return good, fwd[good]

    def _solve_pnp(self, pts_3d, pts_2d):
        if len(pts_3d) < 6:
            return False, _EYE4, 0, 0.0, 999.0

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_3d.astype(np.float64),
            pts_2d.astype(np.float64),
            self.K, self.dist_coeffs,
            iterationsCount=self.ransac_iters,
            reprojectionError=self.reprojection_error,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not ok or inliers is None or len(inliers) < self.min_inliers:
            return False, _EYE4, 0, 0.0, 999.0

        inlier_idx = inliers.ravel()
        pts_3d_in = pts_3d[inlier_idx].astype(np.float64)
        pts_2d_in = pts_2d[inlier_idx].astype(np.float64)

        rvec_ref, tvec_ref = cv2.solvePnPRefineLM(
            pts_3d_in, pts_2d_in, self.K, self.dist_coeffs, rvec.copy(), tvec.copy(),
        )

        proj, _ = cv2.projectPoints(pts_3d_in, rvec_ref, tvec_ref, self.K, self.dist_coeffs)
        proj = proj.reshape(-1, 2)
        residuals = np.linalg.norm(pts_2d_in - proj, axis=1)
        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        R, _ = cv2.Rodrigues(rvec_ref)
        T_CK = np.eye(4, dtype=np.float64)
        T_CK[:3, :3] = R
        T_CK[:3, 3] = tvec_ref.ravel()

        n_inliers = len(inlier_idx)
        inlier_ratio = n_inliers / len(pts_3d)

        return True, T_CK, n_inliers, inlier_ratio, rmse

    def _need_new_keyframe(self, n_tracked, T_WC_new):
        if self._frames_since_kf >= self.kf_max_frames:
            return True
        if n_tracked < self.kf_min_tracked:
            return True
        T_CK = rigid_inv(self._kf_T_WK) @ T_WC_new
        trans = np.linalg.norm(T_CK[:3, 3])
        if trans > self.kf_max_translation:
            return True
        cos_a = np.clip((T_CK[0, 0] + T_CK[1, 1] + T_CK[2, 2] - 1.0) * 0.5, -1.0, 1.0)
        if np.arccos(cos_a) > self.kf_max_rotation:
            return True
        return False
