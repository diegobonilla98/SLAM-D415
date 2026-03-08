import numpy as np


class DenseMapper:
    def __init__(self, voxel_size=0.01, depth_min=0.25, depth_max=6.0,
                 width=640, height=480, fx=0.0, fy=0.0, cx=0.0, cy=0.0,
                 max_points=500000):
        self.voxel_size = voxel_size
        self.depth_min = np.float32(depth_min)
        self.depth_max = np.float32(depth_max)
        self.fx = np.float32(fx)
        self.fy = np.float32(fy)
        self.cx = np.float32(cx)
        self.cy = np.float32(cy)
        self.max_points = max_points

        self._capacity = max_points * 2
        self._points = np.empty((self._capacity, 3), dtype=np.float32)
        self._colors = np.empty((self._capacity, 3), dtype=np.uint8)
        self._size = 0

        self._last_R = np.eye(3, dtype=np.float64)
        self._last_t = np.zeros(3, dtype=np.float64)
        self._last_time = 0.0
        self._count = 0

        self._cached_points = None
        self._cached_colors = None
        self._last_extract_time = 0.0
        self._extract_interval = 2.0

        self.min_translation = 0.02
        self.min_rotation_cos = np.cos(np.radians(2.0))
        self.min_time_gap = 0.3

        ys, xs = np.mgrid[0:int(height), 0:int(width)]
        self._xs = xs.ravel().astype(np.float32)
        self._ys = ys.ravel().astype(np.float32)

    def should_integrate(self, T_WC, timestamp):
        if self._count == 0:
            return True
        diff = T_WC[:3, 3] - self._last_t
        trans = np.sqrt(diff[0] ** 2 + diff[1] ** 2 + diff[2] ** 2)
        R_delta = self._last_R.T @ T_WC[:3, :3]
        cos_a = np.clip((R_delta[0, 0] + R_delta[1, 1] + R_delta[2, 2] - 1.0) * 0.5, -1.0, 1.0)
        dt = timestamp - self._last_time
        return trans > self.min_translation or cos_a < self.min_rotation_cos or dt > self.min_time_gap

    def integrate(self, color_bgr, depth_m, T_WC, timestamp):
        z = depth_m.ravel()
        valid = (z > self.depth_min) & (z < self.depth_max)
        n_valid = valid.sum()
        if n_valid < 100:
            return

        target_pts = 50000
        if n_valid > target_pts:
            h, w = depth_m.shape
            step = max(1, int(np.sqrt(n_valid / target_pts)))
            row_mask = np.zeros((h, w), dtype=bool)
            row_mask[::step, ::step] = True
            valid &= row_mask.ravel()

        xs = self._xs[valid]
        ys = self._ys[valid]
        zv = z[valid]

        x3 = (xs - self.cx) * zv / self.fx
        y3 = (ys - self.cy) * zv / self.fy
        pts_cam = np.column_stack([x3, y3, zv])

        R = T_WC[:3, :3].astype(np.float32)
        t = T_WC[:3, 3].astype(np.float32)
        pts_world = pts_cam @ R.T + t

        color_flat = color_bgr.reshape(-1, 3)[valid]
        colors_rgb = np.ascontiguousarray(color_flat[:, ::-1])

        n_new = len(pts_world)
        needed = self._size + n_new
        if needed > self._capacity:
            if self._size > self.max_points:
                self._voxel_downsample()
                needed = self._size + n_new
            if needed > self._capacity:
                self._capacity = needed * 2
                new_pts = np.empty((self._capacity, 3), dtype=np.float32)
                new_cols = np.empty((self._capacity, 3), dtype=np.uint8)
                new_pts[:self._size] = self._points[:self._size]
                new_cols[:self._size] = self._colors[:self._size]
                self._points = new_pts
                self._colors = new_cols

        self._points[self._size:self._size + n_new] = pts_world
        self._colors[self._size:self._size + n_new] = colors_rgb
        self._size += n_new

        self._last_R = T_WC[:3, :3].copy()
        self._last_t = T_WC[:3, 3].copy()
        self._last_time = timestamp
        self._count += 1

    def _voxel_downsample(self):
        if self._size == 0:
            return
        pts = self._points[:self._size]
        vs = self.voxel_size
        keys = (pts / vs).astype(np.int32)
        hashes = keys[:, 0] * 1000003 + keys[:, 1] * 1009 + keys[:, 2]
        _, unique_idx = np.unique(hashes, return_index=True)
        n = len(unique_idx)
        if n < self._size:
            self._points[:n] = pts[unique_idx]
            self._colors[:n] = self._colors[:self._size][unique_idx]
            self._size = n

    def get_pointcloud(self, timestamp):
        need_extract = (
            (self._cached_points is None and self._count > 0)
            or (timestamp - self._last_extract_time > self._extract_interval and self._count > 0)
        )
        if need_extract:
            if self._size > self.max_points:
                self._voxel_downsample()
            self._cached_points = self._points[:self._size].copy()
            self._cached_colors = self._colors[:self._size].copy()
            self._last_extract_time = timestamp
        return self._cached_points, self._cached_colors
