import threading
import time
from collections import deque

import numpy as np
import pyrealsense2 as rs


class RealSenseThread:
    def __init__(self, width=640, height=480, fps=30, align_to_color=True, buffer_size=30):
        self.width = width
        self.height = height
        self.fps = fps

        self._lock = threading.Lock()
        self._buffer = deque(maxlen=buffer_size)
        self._latest = None
        self._stop = False
        self._thread = None

        self.depth_scale = None
        self.color_intrinsics = None
        self.depth_intrinsics = None

        self._pipeline = rs.pipeline()
        self._config = rs.config()
        self._config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self._config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self._align = rs.align(rs.stream.color) if align_to_color else None

        self._spatial = rs.spatial_filter()
        self._spatial.set_option(rs.option.filter_magnitude, 2)
        self._spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
        self._spatial.set_option(rs.option.filter_smooth_delta, 20)

        self._temporal = rs.temporal_filter()
        self._temporal.set_option(rs.option.filter_smooth_alpha, 0.8)
        self._temporal.set_option(rs.option.filter_smooth_delta, 20)

    def start(self):
        if self._thread is not None:
            return

        profile = self._pipeline.start(self._config)

        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        for s in profile.get_streams():
            intrinsics = s.as_video_stream_profile().get_intrinsics()
            if s.stream_type() == rs.stream.color:
                self.color_intrinsics = intrinsics
            elif s.stream_type() == rs.stream.depth:
                self.depth_intrinsics = intrinsics

        for _ in range(self.fps):
            self._pipeline.wait_for_frames()

        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        self._pipeline.stop()

    def _run(self):
        align = self._align

        while not self._stop:
            frames = self._pipeline.wait_for_frames()
            t = time.monotonic()

            if align:
                frames = align.process(frames)

            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            depth_frame = self._spatial.process(depth_frame).as_depth_frame()
            depth_frame = self._temporal.process(depth_frame).as_depth_frame()

            color_image = np.asanyarray(color_frame.get_data()).copy()
            depth_image = np.asanyarray(depth_frame.get_data()).copy()

            sample = (t, color_image, depth_image)
            with self._lock:
                self._latest = sample
                self._buffer.append(sample)

    def get_latest(self):
        with self._lock:
            return self._latest

    def get_between(self, t0, t1):
        with self._lock:
            return [s for s in self._buffer if t0 < s[0] <= t1]
