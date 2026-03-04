import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import time
import struct

import numpy as np
import zmq

from camera_thread import RealSenseThread
from slam_pipeline import SLAMPipeline

PC_IP = "192.168.1.35"
PORT = 5555
VOXEL_SIZE = 0.01
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30
USE_QUEUE = False

ctx = zmq.Context.instance()
sock = ctx.socket(zmq.PUSH)
sock.setsockopt(zmq.SNDHWM, 2)
sock.setsockopt(zmq.LINGER, 0)
if USE_QUEUE:
    sock.setsockopt(zmq.SNDHWM, 100)
sock.connect(f"tcp://{PC_IP}:{PORT}")
print(f"ZMQ connected to tcp://{PC_IP}:{PORT}")

cam = RealSenseThread(width=CAM_WIDTH, height=CAM_HEIGHT, fps=CAM_FPS)
print("Starting RealSense...")
cam.start()
time.sleep(0.5)

slam = SLAMPipeline(cam, voxel_size=VOXEL_SIZE)
print("Starting SLAM pipeline...")
slam.start()
print("Warming up (2s settle)...")
time.sleep(2.0)
print("SLAM running. Press Ctrl+C to stop.\n")

HEADER_FMT = '<d 16d 3d 9d 4d 3d d d i i'
HEADER_STRUCT = struct.Struct(HEADER_FMT)


def pack_result(r):
    n_pts = len(r.frame_points) if r.frame_points is not None else 0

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
    )

    if n_pts > 0:
        pts_bytes = r.frame_points.tobytes()
        cols_bytes = r.frame_colors.tobytes()
    else:
        pts_bytes = b''
        cols_bytes = b''

    return header, pts_bytes, cols_bytes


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

        header, pts_bytes, cols_bytes = pack_result(result)

        try:
            sock.send_multipart([header, pts_bytes, cols_bytes], copy=False, flags=zmq.NOBLOCK)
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
