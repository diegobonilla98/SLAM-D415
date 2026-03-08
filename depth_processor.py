import numpy as np


class DepthProcessor:
    def __init__(self, min_depth_m=0.25, max_depth_m=6.0, alpha=0.005):
        self.min_depth_m = np.float32(min_depth_m)
        self.max_depth_m = np.float32(max_depth_m)
        self.alpha = np.float32(alpha)

    def process(self, depth_u16, depth_scale):
        scale = np.float32(depth_scale)
        if scale <= 0.0:
            scale = np.float32(0.001)
        elif scale > np.float32(0.05):
            scale *= np.float32(1e-3)
        depth_m = depth_u16.astype(np.float32) * scale
        valid = (depth_m >= self.min_depth_m) & (depth_m <= self.max_depth_m)
        depth_m = np.where(valid, depth_m, np.float32(0.0))
        w_z = np.float32(1.0) / (np.float32(1.0) + self.alpha * depth_m * depth_m)
        w_z[~valid] = 0.0
        return depth_m, valid, w_z
