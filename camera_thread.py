import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from pyorbbecsdk import *


@dataclass
class RGBDSample:
    t_us: int
    color_bgr: np.ndarray
    depth_u16: np.ndarray
    depth_scale: float
    frame_id: int


@dataclass
class IMUSample:
    t_us: int
    kind: str
    xyz: np.ndarray


@dataclass
class CalibrationBundle:
    color_intrinsic: object
    color_distortion: object
    depth_intrinsic: object
    depth_distortion: object
    depth_to_color_extrinsic: object
    accel_intrinsic: object
    gyro_intrinsic: object
    depth_scale: float
    hw_d2c: bool
    color_width: int
    color_height: int
    depth_width: int
    depth_height: int


class GeminiThread:
    def __init__(
        self,
        min_depth_mm=250,
        max_depth_mm=6000,
        depth_work_mode=None,
        rgbd_buffer_size=60,
        imu_buffer_size=6000,
        timer_resync_s=60.0,
    ):
        self._min_depth_mm = min_depth_mm
        self._max_depth_mm = max_depth_mm
        self._depth_work_mode_name = depth_work_mode
        self._rgbd_buffer_size = rgbd_buffer_size
        self._imu_buffer_size = imu_buffer_size
        self._timer_resync_s = timer_resync_s

        self._pipeline = Pipeline()
        self._config = Config()

        self._lock = threading.Lock()
        self._rgbd_deque = deque(maxlen=rgbd_buffer_size)
        self._imu_deque = deque(maxlen=imu_buffer_size)

        self._calibration = None
        self._calib_ready = threading.Event()
        self._color_fmt = None

        self._stop = False
        self._thread = None
        self._frame_id = 0

        self._hw_d2c = False
        self._align_filter = None
        self._depth_filters = []

        self._color_profile = None
        self._depth_profile = None
        self._depth_scale = None
        self._last_timer_sync = 0.0

        self._setup_profiles()

    def _collection_count(self, collection):
        if collection is None:
            return 0
        if hasattr(collection, "get_count"):
            return int(collection.get_count())
        return len(collection)

    def _collection_get(self, collection, index, getter_name):
        if hasattr(collection, getter_name):
            return getattr(collection, getter_name)(index)
        return collection[index]

    def _safe_get_default_video_profile(self, profile_list):
        if profile_list is None:
            return None
        if hasattr(profile_list, "get_default_video_stream_profile"):
            return profile_list.get_default_video_stream_profile()
        if self._collection_count(profile_list) == 0:
            return None
        return profile_list[0]

    def _safe_timestamp_us(self, frame):
        if frame is None:
            return 0
        if hasattr(frame, "get_timestamp_us"):
            return int(frame.get_timestamp_us())
        if hasattr(frame, "get_timestamp"):
            return int(frame.get_timestamp() * 1000.0)
        return 0

    def _normalize_depth_scale(self, scale):
        scale = float(scale)
        if scale <= 0.0:
            return 0.001
        if scale > 0.05:
            return scale * 1e-3
        return scale

    def _setup_profiles(self):
        color_profiles = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        self._color_profile = self._safe_get_default_video_profile(color_profiles)
        self._config.enable_stream(self._color_profile)

        depth_profiles = self._pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)

        d2c_list = self._pipeline.get_d2c_depth_profile_list(self._color_profile, OBAlignMode.HW_MODE)
        if self._collection_count(d2c_list) > 0:
            self._depth_profile = self._safe_get_default_video_profile(d2c_list)
            self._config.enable_stream(self._depth_profile)
            self._config.set_align_mode(OBAlignMode.HW_MODE)
            self._hw_d2c = True
        else:
            self._depth_profile = self._safe_get_default_video_profile(depth_profiles)
            self._config.enable_stream(self._depth_profile)
            self._align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
            self._hw_d2c = False

        self._config.enable_accel_stream()
        self._config.enable_gyro_stream()
        self._config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.ANY_SITUATION)

    def _setup_device(self):
        device = self._pipeline.get_device()

        if self._depth_work_mode_name is not None:
            mode_list = device.get_depth_work_mode_list()
            for i in range(self._collection_count(mode_list)):
                mode = self._collection_get(mode_list, i, "get_depth_work_mode_by_index")
                mode_name = getattr(mode, "name", mode)
                if mode_name == self._depth_work_mode_name:
                    device.set_depth_work_mode(mode_name)
                    break

        self._try_set_int_property(device, OBPropertyID.OB_PROP_MIN_DEPTH_INT, self._min_depth_mm)
        self._try_set_int_property(device, OBPropertyID.OB_PROP_MAX_DEPTH_INT, self._max_depth_mm)

        depth_sensor = device.get_sensor(OBSensorType.DEPTH_SENSOR)
        filter_list = depth_sensor.get_recommended_filters()
        self._depth_filters = []
        if filter_list is not None:
            for i in range(self._collection_count(filter_list)):
                f = self._collection_get(filter_list, i, "get_filter")
                if not hasattr(f, "process"):
                    continue
                if not hasattr(f, "is_enabled") or f.is_enabled():
                    self._depth_filters.append(f)

        device.timer_sync_with_host()
        self._last_timer_sync = time.monotonic()

    def _try_set_int_property(self, device, prop_id, value):
        try:
            device.set_int_property(prop_id, value)
            return True
        except Exception:
            return False

    def start(self):
        if self._thread is not None:
            return

        self._pipeline.enable_frame_sync()
        self._setup_device()
        self._pipeline.start(self._config)

        for _ in range(15):
            frames = self._pipeline.wait_for_frames(200)
            if frames is not None:
                df = frames.get_depth_frame()
                if df is not None and df.get_format() == OBFormat.Y16:
                    self._depth_scale = self._normalize_depth_scale(df.get_depth_scale())
                    break

        if self._depth_scale is None:
            self._depth_scale = 0.001

        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._thread = None
        self._pipeline.stop()

    def _run(self):
        accel_intrinsic_captured = False
        gyro_intrinsic_captured = False
        accel_intrinsic = None
        gyro_intrinsic = None

        while not self._stop:
            now_host = time.monotonic()
            if now_host - self._last_timer_sync > self._timer_resync_s:
                device = self._pipeline.get_device()
                device.timer_sync_with_host()
                self._last_timer_sync = now_host

            frames = self._pipeline.wait_for_frames(100)
            if frames is None:
                continue

            accel_raw = frames.get_frame(OBFrameType.ACCEL_FRAME)
            if accel_raw is not None:
                accel = accel_raw.as_accel_frame()
                if accel is not None:
                    t_us = self._safe_timestamp_us(accel)
                    xyz = np.array([accel.get_x(), accel.get_y(), accel.get_z()], dtype=np.float64)
                    sample = IMUSample(t_us=t_us, kind="accel", xyz=xyz)
                    with self._lock:
                        self._imu_deque.append(sample)
                    if not accel_intrinsic_captured:
                        sp = accel.get_stream_profile()
                        if sp is not None:
                            accel_intrinsic = sp.get_intrinsic()
                            accel_intrinsic_captured = True

            gyro_raw = frames.get_frame(OBFrameType.GYRO_FRAME)
            if gyro_raw is not None:
                gyro = gyro_raw.as_gyro_frame()
                if gyro is not None:
                    t_us = self._safe_timestamp_us(gyro)
                    xyz = np.array([gyro.get_x(), gyro.get_y(), gyro.get_z()], dtype=np.float64)
                    sample = IMUSample(t_us=t_us, kind="gyro", xyz=xyz)
                    with self._lock:
                        self._imu_deque.append(sample)
                    if not gyro_intrinsic_captured:
                        sp = gyro.get_stream_profile()
                        if sp is not None:
                            gyro_intrinsic = sp.get_intrinsic()
                            gyro_intrinsic_captured = True

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if color_frame is None or depth_frame is None:
                continue

            for filt in self._depth_filters:
                depth_frame = filt.process(depth_frame)
                if depth_frame is not None:
                    depth_frame = depth_frame.as_depth_frame()
                if depth_frame is None:
                    break
            if depth_frame is None:
                continue

            if self._align_filter is not None:
                frameset_new = self._align_filter.process(frames)
                if frameset_new is not None:
                    aligned_depth = frameset_new.get_depth_frame()
                    if aligned_depth is not None:
                        depth_frame = aligned_depth

            if depth_frame.get_format() != OBFormat.Y16:
                continue

            color_bgr = self._color_to_bgr(color_frame)
            if color_bgr is None:
                continue

            dw = depth_frame.get_width()
            dh = depth_frame.get_height()
            depth_u16 = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((dh, dw)).copy()

            t_us = self._safe_timestamp_us(depth_frame)
            self._frame_id += 1

            sample = RGBDSample(
                t_us=t_us,
                color_bgr=color_bgr,
                depth_u16=depth_u16,
                depth_scale=self._depth_scale,
                frame_id=self._frame_id,
            )

            with self._lock:
                self._rgbd_deque.append(sample)

            if self._calibration is None:
                ci = self._color_profile.get_intrinsic()
                cd = self._color_profile.get_distortion()
                di = self._depth_profile.get_intrinsic()
                dd = self._depth_profile.get_distortion()
                d2c = self._depth_profile.get_extrinsic_to(self._color_profile)

                self._calibration = CalibrationBundle(
                    color_intrinsic=ci,
                    color_distortion=cd,
                    depth_intrinsic=di,
                    depth_distortion=dd,
                    depth_to_color_extrinsic=d2c,
                    accel_intrinsic=accel_intrinsic,
                    gyro_intrinsic=gyro_intrinsic,
                    depth_scale=self._depth_scale,
                    hw_d2c=self._hw_d2c,
                    color_width=self._color_profile.get_width(),
                    color_height=self._color_profile.get_height(),
                    depth_width=self._depth_profile.get_width(),
                    depth_height=self._depth_profile.get_height(),
                )
                self._calib_ready.set()

    def _color_to_bgr(self, frame):
        w = frame.get_width()
        h = frame.get_height()
        fmt = frame.get_format()
        if self._color_fmt is None:
            self._color_fmt = fmt
        data = np.frombuffer(frame.get_data(), dtype=np.uint8)
        if self._color_fmt == OBFormat.RGB:
            return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR).copy()
        if self._color_fmt == OBFormat.BGR:
            return data.reshape(h, w, 3).copy()
        if self._color_fmt == OBFormat.MJPG:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        if self._color_fmt == OBFormat.YUYV:
            return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2).copy()
        if self._color_fmt == OBFormat.UYVY:
            return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY).copy()
        return None

    def pop_next_rgbd(self):
        with self._lock:
            if len(self._rgbd_deque) == 0:
                return None
            return self._rgbd_deque.popleft()

    def get_imu_between(self, t0_us, t1_us):
        with self._lock:
            return [s for s in self._imu_deque if t0_us < s.t_us <= t1_us]

    def get_all_imu_up_to(self, t_us):
        with self._lock:
            return [s for s in self._imu_deque if s.t_us <= t_us]

    def get_calibration(self, timeout=5.0):
        self._calib_ready.wait(timeout=timeout)
        return self._calibration
