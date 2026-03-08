import struct
import time

import numpy as np
import zmq

PORT = 5555
HEADER_FORMAT = '<d 16d 3d 9d 4d 3d d d i i  i d i 3d 3d 3d 6d i'
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

TRACKING_STATE_NAMES = {0: "initializing", 1: "imu_only", 2: "visual_inertial"}

ctx = zmq.Context.instance()
sock = ctx.socket(zmq.PULL)
sock.setsockopt(zmq.RCVHWM, 2)
sock.setsockopt(zmq.LINGER, 0)
sock.bind(f"tcp://*:{PORT}")

print(f"Receiver bound on tcp://*:{PORT}, waiting...")


def unpack_result(header_bytes, pts_bytes, cols_bytes):
    vals = struct.unpack(HEADER_FORMAT, header_bytes)
    idx = 0

    timestamp = vals[idx]; idx += 1
    T_WC = np.array(vals[idx:idx + 16], dtype=np.float64).reshape(4, 4); idx += 16
    position = np.array(vals[idx:idx + 3], dtype=np.float64); idx += 3
    rotation_matrix = np.array(vals[idx:idx + 9], dtype=np.float64).reshape(3, 3); idx += 9
    quaternion = np.array(vals[idx:idx + 4], dtype=np.float64); idx += 4
    euler_deg = np.array(vals[idx:idx + 3], dtype=np.float64); idx += 3
    confidence = vals[idx]; idx += 1
    fps = vals[idx]; idx += 1
    frame_count = int(vals[idx]); idx += 1
    n_pts = int(vals[idx]); idx += 1

    n_inliers = int(vals[idx]); idx += 1
    reproj_rmse = vals[idx]; idx += 1
    imu_samples_used = int(vals[idx]); idx += 1
    gyro_bias = np.array(vals[idx:idx + 3], dtype=np.float64); idx += 3
    accel_bias = np.array(vals[idx:idx + 3], dtype=np.float64); idx += 3
    velocity = np.array(vals[idx:idx + 3], dtype=np.float64); idx += 3
    pose_cov_diag = np.array(vals[idx:idx + 6], dtype=np.float64); idx += 6
    tracking_state_int = int(vals[idx]); idx += 1
    tracking_state = TRACKING_STATE_NAMES.get(tracking_state_int, "unknown")

    if n_pts > 0 and len(pts_bytes) > 0:
        frame_points = np.frombuffer(pts_bytes, dtype=np.float32).reshape(n_pts, 3)
        frame_colors = np.frombuffer(cols_bytes, dtype=np.uint8).reshape(n_pts, 3)
    else:
        frame_points = np.zeros((0, 3), dtype=np.float32)
        frame_colors = np.zeros((0, 3), dtype=np.uint8)

    return {
        "timestamp": timestamp,
        "T_WC": T_WC,
        "position": position,
        "rotation_matrix": rotation_matrix,
        "quaternion": quaternion,
        "euler_deg": euler_deg,
        "confidence": confidence,
        "fps": fps,
        "frame_count": frame_count,
        "frame_points": frame_points,
        "frame_colors": frame_colors,
        "n_inliers": n_inliers,
        "reproj_rmse": reproj_rmse,
        "imu_samples_used": imu_samples_used,
        "gyro_bias": gyro_bias,
        "accel_bias": accel_bias,
        "velocity": velocity,
        "pose_cov_diag": pose_cov_diag,
        "tracking_state": tracking_state,
    }


while True:
    parts = sock.recv_multipart()
    header_bytes, pts_bytes, cols_bytes = parts[0], parts[1], parts[2]

    result = unpack_result(header_bytes, pts_bytes, cols_bytes)

    p = result["position"]
    e = result["euler_deg"]
    n = len(result["frame_points"])
    print(
        f"[{result['frame_count']:5d}] "
        f"pos=[{p[0]:+7.3f} {p[1]:+7.3f} {p[2]:+7.3f}] "
        f"rpy=[{e[0]:+6.1f} {e[1]:+6.1f} {e[2]:+6.1f}] "
        f"conf={result['confidence']:.2f} pts={n:6d} "
        f"inl={result['n_inliers']:3d} st={result['tracking_state']} "
        f"fps={result['fps']:.1f}"
    )
