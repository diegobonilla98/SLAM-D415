import time
import cv2
import numpy as np
from pyorbbecsdk import *

MIN_DEPTH_MM = 20
MAX_DEPTH_MM = 10000
ENABLE_THRESHOLD_FILTER = True
ENABLE_SPATIAL_FILTER = False
ENABLE_TEMPORAL_FILTER = False
ENABLE_HOLE_FILL_FILTER = False
ENABLE_EDGE_NOISE_REMOVAL_FILTER = True
SPATIAL_KERNEL_SIZE = 5
EDGE_KERNEL_SIZE = 3
HOLE_KERNEL_SIZE = 3
TEMPORAL_ALPHA = 0.6
PRINT_EVERY_N_VIDEO_FRAMES = 30

def filter_depth_mm(depth_mm, prev_depth_mm):
    filtered = depth_mm.copy()
    valid = (filtered > MIN_DEPTH_MM) & (filtered < MAX_DEPTH_MM)
    filtered = np.where(valid, filtered, 0).astype(np.float32)

    if ENABLE_SPATIAL_FILTER:
        kernel = (SPATIAL_KERNEL_SIZE, SPATIAL_KERNEL_SIZE)
        blurred_depth = cv2.GaussianBlur(filtered, kernel, 0)
        blurred_valid = cv2.GaussianBlur(valid.astype(np.float32), kernel, 0)
        filtered = np.where(blurred_valid > 1e-6, blurred_depth / blurred_valid, 0).astype(np.float32)

    if ENABLE_EDGE_NOISE_REMOVAL_FILTER:
        filtered = cv2.medianBlur(filtered, EDGE_KERNEL_SIZE)

    if ENABLE_HOLE_FILL_FILTER:
        kernel = np.ones((HOLE_KERNEL_SIZE, HOLE_KERNEL_SIZE), np.uint8)
        dilated = cv2.dilate(filtered, kernel)
        filtered = np.where(filtered > 0, filtered, dilated).astype(np.float32)

    if ENABLE_TEMPORAL_FILTER and prev_depth_mm is not None:
        filtered = (TEMPORAL_ALPHA * filtered + (1.0 - TEMPORAL_ALPHA) * prev_depth_mm).astype(np.float32)

    if ENABLE_THRESHOLD_FILTER:
        filtered = np.where((filtered > MIN_DEPTH_MM) & (filtered < MAX_DEPTH_MM), filtered, 0).astype(np.float32)

    return filtered

def main():
    pipeline = Pipeline()
    config = Config()

    color_profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    color_profile = color_profiles.get_default_video_stream_profile()
    config.enable_stream(color_profile)

    depth_profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    depth_profile = depth_profiles.get_default_video_stream_profile()
    config.enable_stream(depth_profile)

    config.enable_accel_stream()
    config.enable_gyro_stream()
    config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.ANY_SITUATION)
    pipeline.enable_frame_sync()
    pipeline.start(config)

    color_w = color_profile.get_width()
    color_h = color_profile.get_height()
    depth_w = depth_profile.get_width()
    depth_h = depth_profile.get_height()

    print(f"Color profile: {color_w}x{color_h}")
    print(f"Depth profile: {depth_w}x{depth_h}")
    print("Running (Ctrl+C to stop). No windows; data printed below.\n")

    depth_scale = None
    color_fmt = None
    total_event_counter = 0
    video_frame_counter = 0
    accel_counter = 0
    gyro_counter = 0
    prev_depth_filtered_mm = None
    last_accel = None
    last_gyro = None
    last_report_time = time.monotonic()
    last_report_event_counter = 0
    last_report_video_counter = 0
    last_report_accel_counter = 0
    last_report_gyro_counter = 0

    def color_to_bgr(frame):
        nonlocal color_fmt
        w = frame.get_width()
        h = frame.get_height()
        fmt = frame.get_format()
        if color_fmt is None:
            color_fmt = fmt
            print(f"Color format: {fmt}")
        data = np.frombuffer(frame.get_data(), dtype=np.uint8)
        if color_fmt == OBFormat.RGB:
            return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
        if color_fmt == OBFormat.BGR:
            return data.reshape(h, w, 3)
        if color_fmt == OBFormat.MJPG:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        if color_fmt == OBFormat.YUYV:
            return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
        if color_fmt == OBFormat.UYVY:
            return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
        return None

    try:
        while True:
            frames = pipeline.wait_for_frames(1000)
            if frames is None:
                continue

            total_event_counter += 1
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            accel_raw = frames.get_frame(OBFrameType.ACCEL_FRAME)
            gyro_raw = frames.get_frame(OBFrameType.GYRO_FRAME)
            if accel_raw is not None:
                accel = accel_raw.as_accel_frame()
                if accel is not None:
                    accel_counter += 1
                    last_accel = (accel.get_timestamp(), accel.get_x(), accel.get_y(), accel.get_z())
            if gyro_raw is not None:
                gyro = gyro_raw.as_gyro_frame()
                if gyro is not None:
                    gyro_counter += 1
                    last_gyro = (gyro.get_timestamp(), gyro.get_x(), gyro.get_y(), gyro.get_z())

            if color_frame is None or depth_frame is None:
                continue

            video_frame_counter += 1

            if depth_scale is None and depth_frame.get_format() == OBFormat.Y16:
                depth_scale = depth_frame.get_depth_scale()
                print(f"Depth scale: {depth_scale}")

            color_img = color_to_bgr(color_frame)

            depth_stats = None
            if depth_frame.get_format() == OBFormat.Y16 and depth_scale is not None:
                w = depth_frame.get_width()
                h = depth_frame.get_height()
                depth_u16 = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((h, w))
                depth_mm = depth_u16.astype(np.float32) * depth_scale
                depth_mm = filter_depth_mm(depth_mm, prev_depth_filtered_mm)
                prev_depth_filtered_mm = depth_mm
                valid = (depth_mm > MIN_DEPTH_MM) & (depth_mm < MAX_DEPTH_MM)
                n_valid = int(np.sum(valid))
                if n_valid > 0:
                    depth_stats = (
                        float(np.min(depth_mm[valid])),
                        float(np.max(depth_mm[valid])),
                        float(np.mean(depth_mm[valid])),
                        100.0 * n_valid / (h * w),
                    )
                else:
                    depth_stats = (0.0, 0.0, 0.0, 0.0)

            if video_frame_counter % PRINT_EVERY_N_VIDEO_FRAMES != 0:
                continue

            now = time.monotonic()
            dt = now - last_report_time
            video_fps = 0.0
            event_hz = 0.0
            accel_hz = 0.0
            gyro_hz = 0.0
            if dt > 0:
                video_fps = (video_frame_counter - last_report_video_counter) / dt
                event_hz = (total_event_counter - last_report_event_counter) / dt
                accel_hz = (accel_counter - last_report_accel_counter) / dt
                gyro_hz = (gyro_counter - last_report_gyro_counter) / dt

            color_info = "no"
            if color_img is not None:
                color_info = f"{color_img.shape[1]}x{color_img.shape[0]}"

            depth_info = "no"
            if depth_stats is not None:
                depth_info = f"min={depth_stats[0]:.0f}mm max={depth_stats[1]:.0f}mm mean={depth_stats[2]:.0f}mm valid={depth_stats[3]:.1f}%"

            accel_info = "no"
            if last_accel is not None:
                ts, ax, ay, az = last_accel
                accel_info = f"ts={ts} x={ax:.3f} y={ay:.3f} z={az:.3f}"

            gyro_info = "no"
            if last_gyro is not None:
                ts, gx, gy, gz = last_gyro
                gyro_info = f"ts={ts} x={gx:.3f} y={gy:.3f} z={gz:.3f}"

            print(
                f"video_frame {video_frame_counter} | video_fps={video_fps:.1f} | "
                f"events_hz={event_hz:.1f} | color={color_info} | depth={depth_info} | "
                f"accel_hz={accel_hz:.1f} | accel={accel_info} | gyro_hz={gyro_hz:.1f} | gyro={gyro_info}"
            )

            last_report_time = now
            last_report_event_counter = total_event_counter
            last_report_video_counter = video_frame_counter
            last_report_accel_counter = accel_counter
            last_report_gyro_counter = gyro_counter
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()

if __name__ == "__main__":
    main()
