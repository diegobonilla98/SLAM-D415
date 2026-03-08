import struct
import time

import numpy as np
import open3d as o3d
import zmq

PORT = 5555
HEADER_FORMAT = "<d 16d 3d 9d 4d 3d d d i i  i d i 3d 3d 3d 6d i"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

TRACKING_STATE_NAMES = {0: "initializing", 1: "imu_only", 2: "visual_inertial"}

MAX_MAP_POINTS = 2_000_000
VOXEL_DOWN = 0.005
TRAJ_MIN_DIST = 0.005
POSE_CONFIDENCE = 0.05
TRAJ_CONFIDENCE = 0.20
INTEGRATE_CONFIDENCE = 0.30
STATUS_PERIOD_S = 0.5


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
    verts = np.array([
        [0, 0, 0],
        [-hw, -hh, d],
        [hw, -hh, d],
        [hw, hh, d],
        [-hw, hh, d],
    ], dtype=np.float64)
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    ls = o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(verts),
        o3d.utility.Vector2iVector(lines),
    )
    ls.paint_uniform_color([1.0, 0.45, 0.10])
    return ls, verts.copy()


def set_frustum_pose(ls, base_verts, T_WC):
    R = T_WC[:3, :3]
    t = T_WC[:3, 3]
    posed = (base_verts @ R.T) + t
    ls.points = o3d.utility.Vector3dVector(posed)


def recv_latest_multipart(sock):
    latest = None
    while True:
        try:
            latest = sock.recv_multipart(flags=zmq.NOBLOCK)
        except zmq.Again:
            break
    return latest


def main():
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.PULL)
    sock.setsockopt(zmq.RCVHWM, 2)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(f"tcp://*:{PORT}")

    print(f"Receiver bound on tcp://*:{PORT}, waiting for first frame...")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="SLAM Realtime Viewer", width=1500, height=900)

    render_opt = vis.get_render_option()
    render_opt.background_color = np.array([0.05, 0.05, 0.05], dtype=np.float64)
    render_opt.point_size = 2.0

    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25, origin=[0.0, 0.0, 0.0])
    vis.add_geometry(axes)

    map_pcd = o3d.geometry.PointCloud()
    map_pcd_added = False
    map_points_list = []
    map_colors_list = []
    map_total_pts = 0

    frame_pcd = o3d.geometry.PointCloud()
    frame_pcd_added = False

    traj_ls = o3d.geometry.LineSet()
    traj_ls_added = False
    traj_positions = []

    frustum_ls, frustum_base = create_camera_frustum(scale=0.08)
    vis.add_geometry(frustum_ls)

    view = vis.get_view_control()
    view.set_front([0.35, -0.55, -0.75])
    view.set_lookat([0.0, 0.0, 0.0])
    view.set_up([0.0, 0.0, 1.0])
    view.set_zoom(0.45)
    initial_view_set = False

    downsample_counter = 0
    last_frame_count = -1
    got_first_packet = False
    rx_count_total = 0
    rx_count_period = 0
    last_status_t = time.monotonic()
    last_conf = 0.0
    last_pts = 0

    try:
        while vis.poll_events():
            parts = recv_latest_multipart(sock)

            if parts is None or len(parts) < 3:
                now = time.monotonic()
                if now - last_status_t >= STATUS_PERIOD_S:
                    print(f"rx=0/s last_fc={last_frame_count:5d} conf={last_conf:.2f} pts={last_pts:6d}")
                    rx_count_period = 0
                    last_status_t = now
                vis.update_renderer()
                time.sleep(0.005)
                continue

            header_bytes, pts_bytes, cols_bytes = parts[0], parts[1], parts[2]
            if len(header_bytes) != HEADER_SIZE:
                vis.update_renderer()
                continue

            result = unpack_result(header_bytes, pts_bytes, cols_bytes)
            conf = result["confidence"]
            fc = result["frame_count"]
            rx_count_total += 1
            rx_count_period += 1
            last_conf = conf
            last_pts = len(result["frame_points"])

            if not got_first_packet:
                print(f"First packet received: frame={fc} conf={conf:.2f} pts={last_pts} state={result['tracking_state']}")
                got_first_packet = True

            now = time.monotonic()
            if now - last_status_t >= STATUS_PERIOD_S:
                hz = rx_count_period / (now - last_status_t)
                print(f"rx={hz:4.1f}/s total={rx_count_total:6d} last_fc={fc:5d} conf={conf:.2f} pts={last_pts:6d} st={result['tracking_state']}")
                rx_count_period = 0
                last_status_t = now

            if fc <= last_frame_count:
                vis.update_renderer()
                continue
            last_frame_count = fc

            if conf < POSE_CONFIDENCE:
                vis.update_renderer()
                continue

            T_WC = result["T_WC"]
            pos = result["position"]

            set_frustum_pose(frustum_ls, frustum_base, T_WC)
            vis.update_geometry(frustum_ls)

            if conf >= TRAJ_CONFIDENCE and (len(traj_positions) == 0 or np.linalg.norm(pos - traj_positions[-1]) > TRAJ_MIN_DIST):
                traj_positions.append(pos.copy())

                if len(traj_positions) >= 2:
                    n = len(traj_positions)
                    pts_arr = np.array(traj_positions, dtype=np.float64)
                    lines_arr = [[i, i + 1] for i in range(n - 1)]
                    colors_arr = np.zeros((n - 1, 3), dtype=np.float64)
                    for i in range(n - 1):
                        frac = i / max(1, n - 2)
                        colors_arr[i] = [0.0, 0.3 + 0.7 * frac, 1.0 - 0.7 * frac]

                    traj_ls.points = o3d.utility.Vector3dVector(pts_arr)
                    traj_ls.lines = o3d.utility.Vector2iVector(lines_arr)
                    traj_ls.colors = o3d.utility.Vector3dVector(colors_arr)

                    if not traj_ls_added:
                        vis.add_geometry(traj_ls, reset_bounding_box=False)
                        traj_ls_added = True
                    else:
                        vis.update_geometry(traj_ls)

            pts = result["frame_points"]
            cols = result["frame_colors"]

            if len(pts) > 0:
                pts_f64 = pts.astype(np.float64)
                cols_f64 = cols.astype(np.float64) / 255.0

                frame_pcd.points = o3d.utility.Vector3dVector(pts_f64)
                frame_pcd.colors = o3d.utility.Vector3dVector(cols_f64)
                if not frame_pcd_added:
                    vis.add_geometry(frame_pcd, reset_bounding_box=False)
                    frame_pcd_added = True
                else:
                    vis.update_geometry(frame_pcd)

                if conf >= INTEGRATE_CONFIDENCE:
                    map_points_list.append(pts_f64)
                    map_colors_list.append(cols_f64)
                    map_total_pts += len(pts_f64)

                    downsample_counter += 1
                    if downsample_counter % 5 == 0 or map_total_pts > MAX_MAP_POINTS:
                        all_pts = np.concatenate(map_points_list, axis=0)
                        all_cols = np.concatenate(map_colors_list, axis=0)
                        tmp = o3d.geometry.PointCloud()
                        tmp.points = o3d.utility.Vector3dVector(all_pts)
                        tmp.colors = o3d.utility.Vector3dVector(all_cols)
                        tmp = tmp.voxel_down_sample(VOXEL_DOWN)
                        map_points_list = [np.asarray(tmp.points)]
                        map_colors_list = [np.asarray(tmp.colors)]
                        map_total_pts = len(map_points_list[0])

                        map_pcd.points = tmp.points
                        map_pcd.colors = tmp.colors
                        if not map_pcd_added:
                            vis.add_geometry(map_pcd, reset_bounding_box=False)
                            map_pcd_added = True
                        else:
                            vis.update_geometry(map_pcd)

            if not initial_view_set and len(traj_positions) > 0:
                view.set_lookat(traj_positions[0].tolist())
                initial_view_set = True

            vis.update_renderer()

            e = result["euler_deg"]
            n_map = map_total_pts
            n_traj = len(traj_positions)
            print(
                f"[{fc:5d}] "
                f"pos=[{pos[0]:+7.3f} {pos[1]:+7.3f} {pos[2]:+7.3f}] "
                f"rpy=[{e[0]:+6.1f} {e[1]:+6.1f} {e[2]:+6.1f}] "
                f"conf={conf:.2f} map={n_map:7d} traj={n_traj:5d} "
                f"inl={result['n_inliers']:3d} st={result['tracking_state']} "
                f"fps={result['fps']:.1f}"
            )

    finally:
        vis.destroy_window()
        sock.close(0)


if __name__ == "__main__":
    main()
