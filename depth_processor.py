import cv2
import numpy as np


class DepthProcessor:
    def __init__(self, depth_scale=0.001, min_depth=0.3, max_depth=4.0):
        self.depth_scale = np.float32(depth_scale)
        self.min_depth = np.float32(min_depth)
        self.max_depth = np.float32(max_depth)

    def process(self, depth_u16):
        filtered = cv2.medianBlur(depth_u16, 5)
        depth_m = filtered.astype(np.float32)
        depth_m *= self.depth_scale
        np.putmask(depth_m, (depth_m < self.min_depth) | (depth_m > self.max_depth), 0.0)
        return depth_m
