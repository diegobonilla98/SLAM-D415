import struct
import time
from datetime import datetime
from pathlib import Path

from pangolin_fast import Viewer
import numpy as np
import zmq


PORT = 5555
HEADER_FORMAT = "<d 16d 3d 9d 4d 3d d d i i i d i 3d 3d 3d 6d i"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
TRACKING_STATE_NAMES = {0: "initializing", 1: "imu_only", 2: "visual_inertial"}

MAX_MAP_POINTS = 2_000_000
VOXEL_DOWN = 0.005
TRAJ_MIN_DIST = 0.005
POSE_CONFIDENCE = 0.05
TRAJ_CONFIDENCE = 0.20
INTEGRATE_CONFIDENCE = 0.30
STATUS_PERIOD_S = 0.5

ENABLE_RECEIVER_STABILIZER = True
MAX_TRANSLATION_SPEED_MPS = 2.5
MAX_ROTATION_SPEED_DPS = 260.0
MIN_TRANSLATION_STEP_M = 0.03
MIN_ROTATION_STEP_DEG = 4.0
JUMP_FACTOR = 2.5
SAVE_DIR = Path("saved_pointclouds")

def unpack_result(frame_bytes):
    if len(frame_bytes) < HEADER_SIZE:
        return None

    header_bytes = frame_bytes[:HEADER_SIZE]
    vals = struct.unpack(HEADER_FORMAT, header_bytes)
    idx = 0

    timestamp = vals[idx]
    idx += 1

    T_WC = np.array(vals[idx: idx + 16], dtype=np.float64).reshape(4, 4)
    idx += 16
    position = np.array(vals[idx: idx + 3], dtype=np.float64)
    idx += 3
    rotation_matrix = np.array(vals[idx: idx + 9], dtype=np.float64).reshape(3, 3)
    idx += 9
    quaternion = np.array(vals[idx: idx + 4], dtype=np.float64)
    idx += 4
    euler_deg = np.array(vals[idx: idx + 3], dtype=np.float64)
    idx += 3

    confidence = vals[idx]
    idx += 1
    fps = vals[idx]
    idx += 1
    frame_count = int(vals[idx])
    idx += 1
    n_pts = int(vals[idx])
    idx += 1
    n_inliers = int(vals[idx])
    idx += 1
    reproj_rmse = vals[idx]
    idx += 1
    imu_samples_used = int(vals[idx])
    idx += 1
    gyro_bias = np.array(vals[idx: idx + 3], dtype=np.float64)
    idx += 3
    accel_bias = np.array(vals[idx: idx + 3], dtype=np.float64)
    idx += 3
    velocity = np.array(vals[idx: idx + 3], dtype=np.float64)
    idx += 3
    pose_cov_diag = np.array(vals[idx: idx + 6], dtype=np.float64)
    idx += 6
    tracking_state = TRACKING_STATE_NAMES.get(int(vals[idx]), "unknown")

    payload = frame_bytes[HEADER_SIZE:]
    pts_nbytes = max(0, n_pts) * 12
    cols_nbytes = max(0, n_pts) * 3
    if len(payload) < pts_nbytes + cols_nbytes:
        return None

    pts_bytes = payload[:pts_nbytes]
    cols_bytes = payload[pts_nbytes:pts_nbytes + cols_nbytes]

    max_pts_by_geom = len(pts_bytes) // 12
    max_pts_by_color = len(cols_bytes) // 3
    n_valid = max(0, min(n_pts, max_pts_by_geom, max_pts_by_color))

    if n_valid > 0:
        frame_points = np.frombuffer(pts_bytes, dtype=np.float32, count=n_valid * 3).reshape(n_valid, 3)
        frame_colors = np.frombuffer(cols_bytes, dtype=np.uint8, count=n_valid * 3).reshape(n_valid, 3)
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


def create_camera_frustum(scale=0.08):
    hw = scale * 0.6
    hh = scale * 0.45
    d = scale
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [-hw, -hh, d],
            [hw, -hh, d],
            [hw, hh, d],
            [-hw, hh, d],
        ],
        dtype=np.float32,
    )
    edges = np.array(
        [
            [0, 1],
            [0, 2],
            [0, 3],
            [0, 4],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 1],
        ],
        dtype=np.int32,
    )
    a = verts[edges[:, 0]]
    b = verts[edges[:, 1]]
    rgb = np.tile(np.array([[255, 115, 26]], dtype=np.uint8), (len(edges), 1))
    return a, b, rgb


def voxel_downsample_np(points, colors, voxel_size):
    if len(points) == 0:
        return points, colors
    if voxel_size <= 0.0:
        return points, colors

    vox = np.floor(points / voxel_size).astype(np.int32)
    key_dtype = np.dtype((np.void, vox.dtype.itemsize * vox.shape[1]))
    keys = np.ascontiguousarray(vox).view(key_dtype).ravel()
    _, keep_idx = np.unique(keys, return_index=True)
    keep_idx.sort()

    return points[keep_idx], colors[keep_idx]


def recv_latest_frame(sock):
    latest = None
    while True:
        try:
            latest = sock.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            break
    return latest


def save_rgb_pointcloud_ply(path, points, colors):
    n = min(len(points), len(colors))
    if n <= 0:
        return 0

    xyz = np.ascontiguousarray(points[:n], dtype=np.float32)
    rgb = np.ascontiguousarray(colors[:n], dtype=np.uint8)

    vertex = np.empty(
        n,
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertex["x"] = xyz[:, 0]
    vertex["y"] = xyz[:, 1]
    vertex["z"] = xyz[:, 2]
    vertex["red"] = rgb[:, 0]
    vertex["green"] = rgb[:, 1]
    vertex["blue"] = rgb[:, 2]

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        f.write(header.encode("ascii"))
        vertex.tofile(f)
    return n


def build_traj_lines(traj_positions):
    if len(traj_positions) < 2:
        return None, None, None
    pts = np.asarray(traj_positions, dtype=np.float32)
    a = pts[:-1]
    b = pts[1:]

    m = len(a)
    frac = np.linspace(0.0, 1.0, num=m, dtype=np.float32)
    colors = np.zeros((m, 3), dtype=np.float32)
    colors[:, 1] = 0.3 + 0.7 * frac
    colors[:, 2] = 1.0 - 0.7 * frac

    return a, b, colors


def ensure_rigid_transform(T):
    out = np.array(T, dtype=np.float64, copy=True)
    R = out[:3, :3]
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0.0:
        U[:, -1] *= -1.0
        R_ortho = U @ Vt
    out[:3, :3] = R_ortho
    out[3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out


def invert_rigid_transform(T):
    inv = np.eye(4, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    Rt = R.T
    inv[:3, :3] = Rt
    inv[:3, 3] = -(Rt @ t)
    return inv


def transform_points(points, T):
    if len(points) == 0:
        return points
    R = T[:3, :3].astype(np.float32, copy=False)
    t = T[:3, 3].astype(np.float32, copy=False)
    return ((points @ R.T) + t).astype(np.float32, copy=False)


def rotation_angle_deg(R):
    c = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def rotation_to_euler_deg_zyx(R):
    # ZYX convention: yaw (Z), pitch (Y), roll (X)
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0

    return np.degrees(np.array([roll, pitch, yaw], dtype=np.float64))


def axis_angle_to_rotation(axis, angle_rad):
    x, y, z = axis
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def clamp_delta_rotation(delta_R, max_angle_deg):
    ang = rotation_angle_deg(delta_R)
    if ang <= max_angle_deg + 1e-9:
        return delta_R, ang, False

    skew_vec = np.array(
        [
            delta_R[2, 1] - delta_R[1, 2],
            delta_R[0, 2] - delta_R[2, 0],
            delta_R[1, 0] - delta_R[0, 1],
        ],
        dtype=np.float64,
    )
    n = np.linalg.norm(skew_vec)
    if n < 1e-9:
        diag = np.maximum((np.diag(delta_R) + 1.0) * 0.5, 0.0)
        axis = np.sqrt(diag)
        if np.linalg.norm(axis) < 1e-9:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        axis /= np.linalg.norm(axis)
    else:
        axis = skew_vec / n

    limited = axis_angle_to_rotation(axis, np.deg2rad(max_angle_deg))
    return limited, ang, True


def pose_delta_metrics(prev_T, curr_T):
    dt = curr_T[:3, 3] - prev_T[:3, 3]
    d_m = float(np.linalg.norm(dt))
    d_deg = rotation_angle_deg(prev_T[:3, :3].T @ curr_T[:3, :3])
    return d_m, d_deg


def clamp_pose_step(prev_T, curr_T, max_trans_step_m, max_rot_step_deg):
    prev_t = prev_T[:3, 3]
    curr_t = curr_T[:3, 3]
    d = curr_t - prev_t
    d_m = float(np.linalg.norm(d))
    t_out = curr_t
    trans_clamped = False
    if d_m > max_trans_step_m and d_m > 1e-9:
        t_out = prev_t + d * (max_trans_step_m / d_m)
        trans_clamped = True

    prev_R = prev_T[:3, :3]
    curr_R = curr_T[:3, :3]
    delta_R = prev_R.T @ curr_R
    limited_delta_R, raw_rot_deg, rot_clamped = clamp_delta_rotation(delta_R, max_rot_step_deg)
    R_out = prev_R @ limited_delta_R if rot_clamped else curr_R

    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R_out
    out[:3, 3] = t_out
    return out, d_m, raw_rot_deg, (trans_clamped or rot_clamped)


def main():
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.PULL)
    sock.setsockopt(zmq.CONFLATE, 1)
    sock.setsockopt(zmq.RCVHWM, 1)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(f"tcp://*:{PORT}")

    print(f"Receiver bound on tcp://*:{PORT}, waiting for first frame...")

    vis = Viewer(width=1500, height=900, title="SLAM Realtime Viewer (pangolin_fast)")
    vis.set_camera([1.8, -2.8, 1.7], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    vis.set_projection(60.0, 0.05, 1000.0)
    vis.add_axis("axes", size=0.25)

    fr_a, fr_b, fr_rgb = create_camera_frustum(scale=0.08)
    vis.add_lines("camera_frustum", fr_a, fr_b, rgb=fr_rgb, width=2.0)
    vis.add_bool("save_map_cloud", False)

    vis.start()
    deadline = time.time() + 5.0
    while not vis.is_running() and time.time() < deadline:
        time.sleep(0.01)
    if not vis.is_running():
        raise RuntimeError("Viewer render thread did not start within 5 seconds.")

    map_cloud_added = False
    frame_cloud_added = False

    map_points_list = []
    map_colors_list = []
    map_total_pts = 0

    traj_positions = []
    initial_view_set = False

    downsample_counter = 0
    last_frame_count = -1
    got_first_packet = False
    rx_count_total = 0
    rx_count_period = 0
    last_status_t = time.monotonic()
    last_conf = 0.0
    last_pts = 0

    T_receiver_corr = np.eye(4, dtype=np.float64)
    last_stable_pose = None
    last_pose_ts = None

    jump_count = 0
    clamp_count = 0
    last_save_toggle = False
    latest_frame_points = np.zeros((0, 3), dtype=np.float32)
    latest_frame_colors = np.zeros((0, 3), dtype=np.uint8)

    try:
        while vis.is_running():
            ui = vis.get_ui()
            save_toggle = bool(ui.get("save_map_cloud", False))
            if save_toggle and not last_save_toggle:
                if map_total_pts > 0 and len(map_points_list) > 0 and len(map_colors_list) > 0:
                    save_points = map_points_list[-1]
                    save_colors = map_colors_list[-1]
                    cloud_name = "map"
                elif len(latest_frame_points) > 0:
                    save_points = latest_frame_points
                    save_colors = latest_frame_colors
                    cloud_name = "frame"
                else:
                    save_points = None
                    save_colors = None
                    cloud_name = None

                if save_points is None:
                    print("Save requested, but there is no point cloud data yet.")
                else:
                    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                    out_path = SAVE_DIR / f"slam_{cloud_name}_{ts_str}.ply"
                    try:
                        n_saved = save_rgb_pointcloud_ply(out_path, save_points, save_colors)
                        print(f"Saved {n_saved} points to {out_path}")
                    except Exception as e:
                        print(f"Failed to save point cloud: {e}")
            last_save_toggle = save_toggle

            frame_bytes = recv_latest_frame(sock)

            if frame_bytes is None:
                now = time.monotonic()
                if now - last_status_t >= STATUS_PERIOD_S:
                    print(
                        f"rx=0/s last_fc={last_frame_count:5d} conf={last_conf:.2f} pts={last_pts:6d} "
                        f"jump={jump_count:4d} clamp={clamp_count:4d}"
                    )
                    rx_count_period = 0
                    last_status_t = now
                time.sleep(0.005)
                continue

            result = unpack_result(frame_bytes)
            if result is None:
                continue
            conf = result["confidence"]
            fc = result["frame_count"]
            rx_count_total += 1
            rx_count_period += 1
            last_conf = conf
            last_pts = len(result["frame_points"])

            if not got_first_packet:
                print(
                    f"First packet received: frame={fc} conf={conf:.2f} pts={last_pts} "
                    f"state={result['tracking_state']}"
                )
                got_first_packet = True

            now = time.monotonic()
            if now - last_status_t >= STATUS_PERIOD_S:
                hz = rx_count_period / (now - last_status_t)
                print(
                    f"rx={hz:4.1f}/s total={rx_count_total:6d} last_fc={fc:5d} conf={conf:.2f} pts={last_pts:6d} "
                    f"state={result['tracking_state']:14s} "
                    f"jump={jump_count:4d} clamp={clamp_count:4d}"
                )
                rx_count_period = 0
                last_status_t = now

            if fc <= last_frame_count:
                # Sender may have restarted and reset frame_count.
                if fc < last_frame_count - 1000:
                    print("Detected frame_count reset. Reinitializing continuity state.")
                    last_frame_count = fc
                    last_stable_pose = None
                    last_pose_ts = None
                    T_receiver_corr = np.eye(4, dtype=np.float64)
                    traj_positions = []
                    map_points_list = []
                    map_colors_list = []
                    map_total_pts = 0
                    map_cloud_added = False
                    initial_view_set = False
                continue
            last_frame_count = fc

            tracking_state = result["tracking_state"]
            if conf < POSE_CONFIDENCE:
                continue

            raw_T_WC = ensure_rigid_transform(result["T_WC"])
            raw_pts = result["frame_points"]
            cols = result["frame_colors"]

            T_stable = ensure_rigid_transform(T_receiver_corr @ raw_T_WC)
            pts_stable = transform_points(raw_pts, T_receiver_corr)
            pos = T_stable[:3, 3]

            ts = float(result["timestamp"])
            if last_pose_ts is not None and ts > last_pose_ts:
                dt_pose = ts - last_pose_ts
            elif result["fps"] > 1e-6:
                dt_pose = 1.0 / float(result["fps"])
            else:
                dt_pose = 1.0 / 30.0
            dt_pose = float(np.clip(dt_pose, 1e-3, 0.5))

            max_step_m = max(MIN_TRANSLATION_STEP_M, MAX_TRANSLATION_SPEED_MPS * dt_pose)
            max_step_deg = max(MIN_ROTATION_STEP_DEG, MAX_ROTATION_SPEED_DPS * dt_pose)

            jump_detected = False
            was_clamped = False
            raw_step_m = 0.0
            raw_step_deg = 0.0

            if ENABLE_RECEIVER_STABILIZER and last_stable_pose is not None:
                raw_step_m, raw_step_deg = pose_delta_metrics(last_stable_pose, T_stable)
                jump_detected = (raw_step_m > JUMP_FACTOR * max_step_m) or (raw_step_deg > JUMP_FACTOR * max_step_deg)

                if jump_detected:
                    jump_count += 1
                    # Persistently rebase stream when a discontinuity is detected.
                    T_limited, _, _, _ = clamp_pose_step(last_stable_pose, T_stable, max_step_m, max_step_deg)
                    corr_update = ensure_rigid_transform(T_limited @ invert_rigid_transform(T_stable))
                    T_receiver_corr = ensure_rigid_transform(corr_update @ T_receiver_corr)
                    T_stable = ensure_rigid_transform(T_receiver_corr @ raw_T_WC)
                    pts_stable = transform_points(raw_pts, T_receiver_corr)
                    pos = T_stable[:3, 3]
                    was_clamped = True
                    clamp_count += 1

                if not jump_detected:
                    T_limited, _, _, was_clamped = clamp_pose_step(last_stable_pose, T_stable, max_step_m, max_step_deg)
                if was_clamped and not jump_detected:
                    clamp_count += 1
                    adjust = ensure_rigid_transform(T_limited @ invert_rigid_transform(T_stable))
                    T_stable = T_limited
                    pts_stable = transform_points(pts_stable, adjust)
                    pos = T_stable[:3, 3]

            unresolved_jump = jump_detected and was_clamped

            vis.set_pose("camera_frustum", T_stable.astype(np.float32))

            if conf >= TRAJ_CONFIDENCE and (
                len(traj_positions) == 0 or np.linalg.norm(pos - traj_positions[-1]) > TRAJ_MIN_DIST
            ):
                traj_positions.append(pos.copy())
                tr_a, tr_b, tr_rgb = build_traj_lines(traj_positions)
                if tr_a is not None:
                    vis.add_lines("trajectory", tr_a, tr_b, rgb=tr_rgb, width=2.0)

            pts = pts_stable
            latest_frame_points = np.array(pts, copy=True)
            latest_frame_colors = np.array(cols, copy=True)

            if len(pts) > 0:
                if not frame_cloud_added:
                    vis.add_points("frame_cloud", pts, rgb=cols, point_size=2.0, dynamic=True)
                    frame_cloud_added = True
                else:
                    vis.update_points("frame_cloud", xyz=pts, rgb=cols)

                if conf >= INTEGRATE_CONFIDENCE and tracking_state == "visual_inertial" and not unresolved_jump:
                    map_points_list.append(np.array(pts, copy=True))
                    map_colors_list.append(np.array(cols, copy=True))
                    map_total_pts += len(pts)

                    downsample_counter += 1
                    if downsample_counter % 5 == 0 or map_total_pts > MAX_MAP_POINTS:
                        all_pts = np.concatenate(map_points_list, axis=0).astype(np.float32, copy=False)
                        all_cols = np.concatenate(map_colors_list, axis=0).astype(np.uint8, copy=False)
                        ds_pts, ds_cols = voxel_downsample_np(all_pts, all_cols, VOXEL_DOWN)

                        map_points_list = [ds_pts]
                        map_colors_list = [ds_cols]
                        map_total_pts = len(ds_pts)

                        if not map_cloud_added:
                            vis.add_points("map_cloud", ds_pts, rgb=ds_cols, point_size=2.0, dynamic=True)
                            map_cloud_added = True
                        else:
                            vis.update_points("map_cloud", xyz=ds_pts, rgb=ds_cols)

            if not initial_view_set and len(traj_positions) > 0:
                first = traj_positions[0]
                eye = (first + np.array([1.8, -2.8, 1.7], dtype=np.float64)).astype(np.float32)
                vis.set_camera(eye.tolist(), first.astype(np.float32).tolist(), [0.0, 0.0, 1.0])
                initial_view_set = True

            last_stable_pose = np.array(T_stable, copy=True)
            last_pose_ts = ts

            e = rotation_to_euler_deg_zyx(T_stable[:3, :3])
            n_map = map_total_pts
            n_traj = len(traj_positions)
            flags = []
            if jump_detected:
                flags.append("jump")
            if was_clamped:
                flags.append("clamp")
            if unresolved_jump:
                flags.append("skip-map")
            flag_text = "|".join(flags) if flags else "ok"

            print(
                f"[{fc:5d}] "
                f"pos=[{pos[0]:+7.3f} {pos[1]:+7.3f} {pos[2]:+7.3f}] "
                f"rpy=[{e[0]:+6.1f} {e[1]:+6.1f} {e[2]:+6.1f}] "
                f"conf={conf:.2f} map={n_map:7d} traj={n_traj:5d} "
                f"inl={result['n_inliers']:3d} rmse={result['reproj_rmse']:.2f} "
                f"imu={result['imu_samples_used']:3d} st={tracking_state:14s} "
                f"step={raw_step_m:4.2f}m/{raw_step_deg:5.1f}deg "
                f"flag={flag_text:12s} "
                f"fps={result['fps']:.1f}"
            )

    finally:
        vis.stop()
        sock.close(0)


if __name__ == "__main__":
    main()
