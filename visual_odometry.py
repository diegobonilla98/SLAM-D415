import cv2
import numpy as np


_EYE4 = np.eye(4, dtype=np.float64)
_EYE4_32 = np.eye(4, dtype=np.float32)


class VisualOdometry:
    def __init__(
        self,
        camera_matrix,
        min_depth=0.3,
        max_depth=4.0,
        max_step_translation=0.25,
        max_step_rotation_deg=20.0,
        keyframe_max_frames=15,
        keyframe_translation_thr=0.05,
        keyframe_rotation_deg_thr=3.0,
    ):
        self.K = camera_matrix.astype(np.float64)
        self.fx = self.K[0, 0]
        self.fy = self.K[1, 1]
        self.cx = self.K[0, 2]
        self.cy = self.K[1, 2]
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.max_step_translation = float(max_step_translation)
        self.max_step_rotation = float(np.radians(max_step_rotation_deg))
        self._kf_max_frames = int(keyframe_max_frames)
        self._kf_translation_thr = float(keyframe_translation_thr)
        self._kf_rotation_thr = float(np.radians(keyframe_rotation_deg_thr))

        self.iter_counts = [7, 5, 3]
        self.min_gradient_magnitudes = [5, 3, 1]
        self.max_points_part = 0.5
        self.max_depth_diff = 0.25

        self.odom_rgb = cv2.rgbd.RgbdOdometry_create(
            cameraMatrix=self.K,
            minDepth=np.float32(min_depth),
            maxDepth=np.float32(max_depth),
            maxDepthDiff=np.float32(self.max_depth_diff),
            iterCounts=np.array(self.iter_counts, dtype=np.int32),
            minGradientMagnitudes=np.array(self.min_gradient_magnitudes, dtype=np.float32),
            maxPointsPart=np.float32(self.max_points_part),
            transformType=cv2.rgbd.Odometry_RIGID_BODY_MOTION,
        )

        self._key_gray = None
        self._key_depth = None
        self._key_mask = None
        self._T_key_to_prev = _EYE4.copy()
        self._frames_since_key = 0

        self._prev_gray = None
        self._prev_depth = None
        self._prev_mask = None

        self._min_d = np.float32(min_depth)
        self._max_d = np.float32(max_depth)

    def reset(self):
        self._key_gray = None
        self._key_depth = None
        self._key_mask = None
        self._T_key_to_prev = _EYE4.copy()
        self._frames_since_key = 0
        self._prev_gray = None
        self._prev_depth = None
        self._prev_mask = None

    def _set_keyframe(self, gray, depth_f, mask):
        self._key_gray = gray
        self._key_depth = depth_f
        self._key_mask = mask
        self._T_key_to_prev = _EYE4.copy()
        self._frames_since_key = 0

    def compute(self, gray_u8, depth_m, init_rt=None):
        depth_f = depth_m if depth_m.dtype == np.float32 else depth_m.astype(np.float32)
        mask = np.empty(depth_f.shape, dtype=np.uint8)
        np.multiply((depth_f > self._min_d) & (depth_f < self._max_d), 255, out=mask, casting='unsafe')

        if self._key_gray is None:
            self._set_keyframe(gray_u8.copy(), depth_f.copy(), mask)
            self._prev_gray = gray_u8.copy()
            self._prev_depth = depth_f.copy()
            self._prev_mask = mask.copy()
            return True, _EYE4.copy(), 1.0

        init_key_curr = init_rt @ self._T_key_to_prev if init_rt is not None else self._T_key_to_prev

        T_key_curr = None

        success, T_kc = self._try_compute(
            self._key_gray, self._key_depth, self._key_mask,
            gray_u8, depth_f, mask, init_key_curr,
        )
        if success:
            T_key_curr = T_kc

        if T_key_curr is None:
            success, T_kc = self._try_compute(
                self._key_gray, self._key_depth, self._key_mask,
                gray_u8, depth_f, mask, self._T_key_to_prev,
            )
            if success:
                T_key_curr = T_kc

        if T_key_curr is None and self._prev_gray is not None:
            ok_prev, Rt_prev = self._try_compute(
                self._prev_gray, self._prev_depth, self._prev_mask,
                gray_u8, depth_f, mask, init_rt,
            )
            if ok_prev:
                T_key_curr = Rt_prev @ self._T_key_to_prev

        if T_key_curr is None:
            self._frames_since_key += 1
            if self._frames_since_key >= self._kf_max_frames:
                self._set_keyframe(gray_u8.copy(), depth_f.copy(), mask)
                self._prev_gray = gray_u8.copy()
                self._prev_depth = depth_f.copy()
                self._prev_mask = mask.copy()
            return False, _EYE4.copy(), 0.0

        R_tkp = self._T_key_to_prev[:3, :3]
        t_tkp = self._T_key_to_prev[:3, 3]
        R_inv = R_tkp.T
        Rt = np.empty((4, 4), dtype=np.float64)
        Rt[:3, :3] = T_key_curr[:3, :3] @ R_inv
        Rt[:3, 3] = T_key_curr[:3, 3] - Rt[:3, :3] @ t_tkp
        Rt[3, :] = (0, 0, 0, 1)

        norm_t = np.linalg.norm(Rt[:3, 3])
        cos_a = np.clip((Rt[0, 0] + Rt[1, 1] + Rt[2, 2] - 1.0) * 0.5, -1.0, 1.0)
        angle = np.arccos(cos_a)
        if norm_t > self.max_step_translation or angle > self.max_step_rotation:
            self._frames_since_key += 1
            if self._frames_since_key >= self._kf_max_frames:
                self._set_keyframe(gray_u8.copy(), depth_f.copy(), mask)
                self._prev_gray = gray_u8.copy()
                self._prev_depth = depth_f.copy()
                self._prev_mask = mask.copy()
            return False, _EYE4.copy(), 0.0

        confidence = self._score(self._prev_depth, depth_f, Rt)

        self._T_key_to_prev = T_key_curr
        self._prev_gray = gray_u8.copy()
        self._prev_depth = depth_f.copy()
        self._prev_mask = mask
        self._frames_since_key += 1

        key_t = np.linalg.norm(T_key_curr[:3, 3])
        key_cos = np.clip((T_key_curr[0, 0] + T_key_curr[1, 1] + T_key_curr[2, 2] - 1.0) * 0.5, -1.0, 1.0)
        key_angle = np.arccos(key_cos)
        if (key_t > self._kf_translation_thr or
                key_angle > self._kf_rotation_thr or
                self._frames_since_key >= self._kf_max_frames):
            self._set_keyframe(gray_u8.copy(), depth_f.copy(), mask)

        return True, Rt, confidence

    def _try_compute(self, src_gray, src_depth, src_mask, dst_gray, dst_depth, dst_mask, init_rt):
        try:
            Rt_out = _EYE4.copy()
            if init_rt is not None:
                ret, Rt = self.odom_rgb.compute(
                    src_gray, src_depth, src_mask,
                    dst_gray, dst_depth, dst_mask,
                    Rt_out, init_rt.astype(np.float64),
                )
            else:
                ret, Rt = self.odom_rgb.compute(
                    src_gray, src_depth, src_mask,
                    dst_gray, dst_depth, dst_mask,
                    Rt_out,
                )
            if ret and Rt is not None and Rt.shape == (4, 4) and np.isfinite(Rt).all():
                return True, Rt
        except cv2.error:
            pass
        return False, None

    def _score(self, prev_depth, curr_depth, Rt):
        h, w = curr_depth.shape
        step = max(1, int(np.sqrt(h * w / 1500)))
        ys_grid = np.arange(0, h, step)
        xs_grid = np.arange(0, w, step)
        ys, xs = np.meshgrid(ys_grid, xs_grid, indexing='ij')
        ys = ys.ravel()
        xs = xs.ravel()
        z = curr_depth[ys, xs]
        valid = z > 0
        if valid.sum() < 50:
            return 0.0

        ys = ys[valid].astype(np.float64)
        xs = xs[valid].astype(np.float64)
        z = z[valid].astype(np.float64)

        x3 = (xs - self.cx) * z / self.fx
        y3 = (ys - self.cy) * z / self.fy

        R = Rt[:3, :3]
        t = Rt[:3, 3]
        pts_x = R[0, 0] * x3 + R[0, 1] * y3 + R[0, 2] * z + t[0]
        pts_y = R[1, 0] * x3 + R[1, 1] * y3 + R[1, 2] * z + t[1]
        pts_z = R[2, 0] * x3 + R[2, 1] * y3 + R[2, 2] * z + t[2]

        ok = pts_z > 0.01
        if ok.sum() < 10:
            return 0.0

        inv_z = 1.0 / pts_z[ok]
        xp = (pts_x[ok] * self.fx * inv_z + self.cx).astype(np.intp)
        yp = (pts_y[ok] * self.fy * inv_z + self.cy).astype(np.intp)

        ib = (xp >= 0) & (xp < w) & (yp >= 0) & (yp < h)
        if ib.sum() < 10:
            return 0.0

        d_ref = prev_depth[yp[ib], xp[ib]]
        has_d = d_ref > 0
        if has_d.sum() < 5:
            return 0.0

        median_z = float(np.median(z))
        inlier_thr = max(0.02, 0.04 * median_z)
        med_norm = max(0.03, 0.07 * median_z)

        res = np.abs(pts_z[ok][ib][has_d] - d_ref[has_d])
        inlier = float((res < inlier_thr).mean())
        med = float(np.median(res))
        score = 0.7 * inlier + 0.3 * max(0.0, 1.0 - med / med_norm)
        return float(np.clip(score, 0.0, 1.0))
