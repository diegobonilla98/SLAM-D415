import os
CPU_THREADS = "8"
os.environ.setdefault('OPENBLAS_NUM_THREADS', CPU_THREADS)
os.environ.setdefault('OMP_NUM_THREADS', CPU_THREADS)
os.environ.setdefault('MKL_NUM_THREADS', CPU_THREADS)
os.environ.setdefault('NUMEXPR_NUM_THREADS', CPU_THREADS)

import time
import struct

import numpy as np
import zmq

from camera_thread import GeminiThread
from slam_pipeline import SLAMPipeline

PC_IP = "192.168.1.35"
PORT = 5555
VOXEL_SIZE = 0.01
USE_QUEUE = False

TRACKING_STATE_MAP = {"initializing": 0, "imu_only": 1, "visual_inertial": 2}

HEADER_FMT = '<d 16d 3d 9d 4d 3d d d i i  i d i 3d 3d 3d 6d i'
HEADER_STRUCT = struct.Struct(HEADER_FMT)

ctx = zmq.Context.instance()
sock = ctx.socket(zmq.PUSH)
sock.setsockopt(zmq.LINGER, 0)
if USE_QUEUE:
    sock.setsockopt(zmq.SNDHWM, 100)
else:
    sock.setsockopt(zmq.CONFLATE, 1)
    sock.setsockopt(zmq.SNDHWM, 1)
sock.connect(f"tcp://{PC_IP}:{PORT}")
print(f"ZMQ connected to tcp://{PC_IP}:{PORT}")

cam = GeminiThread()
print("Starting Gemini 2L...")
cam.start()
time.sleep(1.0)

slam = SLAMPipeline(cam, voxel_size=VOXEL_SIZE)
print("Starting SLAM pipeline...")
slam.start()
print("Warming up (2s settle)...")
time.sleep(2.0)
print("SLAM running. Press Ctrl+C to stop.\n")


def pack_result(r):
    n_pts = len(r.frame_points) if r.frame_points is not None else 0
    ts_int = TRACKING_STATE_MAP.get(r.tracking_state, 0)

    header = HEADER_STRUCT.pack(
        r.timestamp,
        *r.T_WC.ravel().tolist(),
        *r.position.tolist(),
        *r.rotation_matrix.ravel().tolist(),
        *r.quaternion.tolist(),
        *r.euler_deg.tolist(),
        r.confidence,
        r.fps,
        r.frame_count,
        n_pts,
        r.n_inliers,
        r.reproj_rmse,
        r.imu_samples_used,
        *r.gyro_bias.tolist(),
        *r.accel_bias.tolist(),
        *r.velocity.tolist(),
        *r.pose_cov_diag.tolist(),
        ts_int,
    )

    if n_pts > 0:
        pts_bytes = r.frame_points.tobytes()
        cols_bytes = r.frame_colors.tobytes()
    else:
        pts_bytes = b''
        cols_bytes = b''

    return header + pts_bytes + cols_bytes


last_sent_frame = -1
dropped = 0

try:
    while True:
        result = slam.get_result()
        if result is None:
            time.sleep(0.005)
            continue

        if not USE_QUEUE and result.frame_count == last_sent_frame:
            time.sleep(0.001)
            continue

        frame_bytes = pack_result(result)

        try:
            sock.send(frame_bytes, copy=False, flags=zmq.NOBLOCK)
            last_sent_frame = result.frame_count
        except zmq.Again:
            dropped += 1
            if not USE_QUEUE:
                time.sleep(0.005)
            continue

        p = result.position
        e = result.euler_deg
        n = len(result.frame_points) if result.frame_points is not None else 0
        drop_tag = f" drop={dropped}" if dropped else ""
        print(
            f"[{result.frame_count:5d}] "
            f"pos=[{p[0]:+7.3f} {p[1]:+7.3f} {p[2]:+7.3f}] "
            f"rpy=[{e[0]:+6.1f} {e[1]:+6.1f} {e[2]:+6.1f}] "
            f"conf={result.confidence:.2f} pts={n:6d} "
            f"inl={result.n_inliers:3d} rmse={result.reproj_rmse:.2f} "
            f"imu={result.imu_samples_used:3d} st={result.tracking_state} "
            f"fps={result.fps:.1f}{drop_tag}"
        )

        if not USE_QUEUE:
            time.sleep(0.005)
        else:
            time.sleep(0.001)

except KeyboardInterrupt:
    print("\nStopping...")

slam.stop()
cam.stop()
sock.close()
ctx.term()
print("Done.")
