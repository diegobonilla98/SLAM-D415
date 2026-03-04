import cv2
import numpy as np


_EYE4 = np.eye(4, dtype=np.float64)
_DIST = np.zeros(4, dtype=np.float64)


def _rigid_inv(T):
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.empty((4, 4), dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -(R.T @ t)
    out[3, :] = (0.0, 0.0, 0.0, 1.0)
    return out


class VisualOdometry:
    def __init__(
        self,
        camera_matrix,
        min_depth=0.3,
        max_depth=4.0,
        max_features=300,
        min_inliers=20,
        kf_min_tracked=50,
        kf_max_frames=30,
        kf_max_translation=0.3,
        kf_max_rotation_deg=20.0,
        reprojection_error=3.0,
        ransac_iters=200,
    ):
        self.K = camera_matrix.astype(np.float64)
        self.fx = self.K[0, 0]
        self.fy = self.K[1, 1]
        self.cx = self.K[0, 2]
        self.cy = self.K[1, 2]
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
        self._T_WC = _EYE4.copy()
        self._frames_since_kf = 0
        self._initialized = False

    def compute(self, gray_u8, depth_m):
        if not self._initialized:
            pts_2d, pts_3d = self._detect_and_backproject(gray_u8, depth_m)
            if len(pts_3d) < self.min_inliers:
                return False, self._T_WC.copy(), 0.0

            self._kf_gray = gray_u8.copy()
            self._kf_pts_2d = pts_2d
            self._kf_pts_3d = pts_3d
            self._kf_T_WK = _EYE4.copy()

            self._prev_gray = gray_u8.copy()
            self._prev_pts_2d = pts_2d.copy()
            self._prev_pts_3d = pts_3d.copy()

            self._T_WC = _EYE4.copy()
            self._frames_since_kf = 0
            self._initialized = True
            return True, self._T_WC.copy(), 1.0

        success = False
        T_WC_new = None
        confidence = 0.0
        n_inliers_final = 0
        used_fallback = False

        good_mask, curr_pts = self._track_lk(self._kf_gray, gray_u8, self._kf_pts_2d)
        if good_mask.sum() >= self.min_inliers:
            kf_3d = self._kf_pts_3d[good_mask]
            ok, T_CK, n_inliers, inlier_ratio = self._solve_pnp(kf_3d, curr_pts)
            if ok and n_inliers >= self.min_inliers:
                T_WC_new = self._kf_T_WK @ _rigid_inv(T_CK)
                confidence = inlier_ratio
                n_inliers_final = n_inliers
                success = True

        if not success and self._prev_gray is not None and self._prev_pts_2d is not None:
            good_ff, curr_pts_ff = self._track_lk(self._prev_gray, gray_u8, self._prev_pts_2d)
            if good_ff.sum() >= self.min_inliers:
                prev_3d = self._prev_pts_3d[good_ff]
                ok, T_CP, n_inliers, inlier_ratio = self._solve_pnp(prev_3d, curr_pts_ff)
                if ok and n_inliers >= self.min_inliers:
                    T_WP = self._T_WC
                    T_WC_new = T_WP @ _rigid_inv(T_CP)
                    confidence = inlier_ratio * 0.8
                    n_inliers_final = n_inliers
                    success = True
                    used_fallback = True

        if success:
            self._T_WC = T_WC_new

        prev_pts_2d, prev_pts_3d = self._detect_and_backproject(gray_u8, depth_m)
        self._prev_gray = gray_u8.copy()
        self._prev_pts_2d = prev_pts_2d
        self._prev_pts_3d = prev_pts_3d
        self._frames_since_kf += 1

        if success:
            need_kf = used_fallback or self._need_new_keyframe(n_inliers_final, T_WC_new)
            if need_kf and len(prev_pts_3d) >= self.min_inliers:
                self._kf_gray = gray_u8.copy()
                self._kf_pts_2d = prev_pts_2d.copy()
                self._kf_pts_3d = prev_pts_3d.copy()
                self._kf_T_WK = self._T_WC.copy()
                self._frames_since_kf = 0
        else:
            if len(prev_pts_3d) >= self.min_inliers:
                self._kf_gray = gray_u8.copy()
                self._kf_pts_2d = prev_pts_2d.copy()
                self._kf_pts_3d = prev_pts_3d.copy()
                self._kf_T_WK = self._T_WC.copy()
                self._frames_since_kf = 0

        return success, self._T_WC.copy(), confidence

    def _detect_and_backproject(self, gray, depth_m):
        pts = cv2.goodFeaturesToTrack(
            gray, self.max_features, qualityLevel=0.01, minDistance=20, blockSize=7,
        )
        if pts is None or len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.float64)

        pts_2d = pts.reshape(-1, 2)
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

    def _track_lk(self, prev_gray, curr_gray, prev_pts):
        n = len(prev_pts)
        if n < 5:
            return np.zeros(0, dtype=bool), np.zeros((0, 2), dtype=np.float32)

        prev_pts_cv = prev_pts.reshape(-1, 1, 2).astype(np.float32)
        fwd, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts_cv, None, **self._lk_params)
        back, st_back, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, fwd, None, **self._lk_params)

        fwd = fwd.reshape(-1, 2)
        back = back.reshape(-1, 2)
        fb_err = np.linalg.norm(prev_pts.astype(np.float32) - back, axis=1)

        good = (st_fwd.ravel() == 1) & (st_back.ravel() == 1) & (fb_err < 1.0)
        return good, fwd[good]

    def _solve_pnp(self, pts_3d, pts_2d):
        if len(pts_3d) < 6:
            return False, _EYE4, 0, 0.0

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_3d.astype(np.float64),
            pts_2d.astype(np.float64),
            self.K, _DIST,
            iterationsCount=self.ransac_iters,
            reprojectionError=self.reprojection_error,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not ok or inliers is None or len(inliers) < self.min_inliers:
            return False, _EYE4, 0, 0.0

        R, _ = cv2.Rodrigues(rvec)
        T_CK = np.empty((4, 4), dtype=np.float64)
        T_CK[:3, :3] = R
        T_CK[:3, 3] = tvec.ravel()
        T_CK[3, :] = (0.0, 0.0, 0.0, 1.0)

        n_inliers = len(inliers)
        inlier_ratio = n_inliers / len(pts_3d)

        return True, T_CK, n_inliers, inlier_ratio

    def _need_new_keyframe(self, n_tracked, T_WC_new):
        if self._frames_since_kf >= self.kf_max_frames:
            return True
        if n_tracked < self.kf_min_tracked:
            return True
        T_CK = _rigid_inv(self._kf_T_WK) @ T_WC_new
        trans = np.linalg.norm(T_CK[:3, 3])
        if trans > self.kf_max_translation:
            return True
        cos_a = np.clip((T_CK[0, 0] + T_CK[1, 1] + T_CK[2, 2] - 1.0) * 0.5, -1.0, 1.0)
        if np.arccos(cos_a) > self.kf_max_rotation:
            return True
        return False
