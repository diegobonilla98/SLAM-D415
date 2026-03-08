import os
import time

CPU_THREADS = "8"
os.environ.setdefault('OPENBLAS_NUM_THREADS', CPU_THREADS)
os.environ.setdefault('OMP_NUM_THREADS', CPU_THREADS)
os.environ.setdefault('MKL_NUM_THREADS', CPU_THREADS)
os.environ.setdefault('NUMEXPR_NUM_THREADS', CPU_THREADS)

from camera_thread import GeminiThread
from slam_pipeline import SLAMPipeline

VOXEL_SIZE = 0.01

cam = GeminiThread()
print("Starting Gemini 2L...")
cam.start()
time.sleep(1.0)

slam = SLAMPipeline(cam, voxel_size=VOXEL_SIZE)
print("Starting SLAM pipeline...")
slam.start()
print("SLAM running. Press Ctrl+C to stop.\n")

try:
    while True:
        result = slam.get_result()
        if result is not None:
            p = result.position
            e = result.euler_deg
            n = len(result.frame_points) if result.frame_points is not None else 0
            print(
                f"[{result.frame_count:5d}] "
                f"pos=[{p[0]:+7.3f} {p[1]:+7.3f} {p[2]:+7.3f}] "
                f"rpy=[{e[0]:+6.1f} {e[1]:+6.1f} {e[2]:+6.1f}] "
                f"conf={result.confidence:.2f} pts={n:6d} "
                f"inl={result.n_inliers:3d} rmse={result.reproj_rmse:.2f} "
                f"imu={result.imu_samples_used:3d} st={result.tracking_state} "
                f"fps={result.fps:.1f}"
            )
        time.sleep(0.033)
except KeyboardInterrupt:
    print("\nStopping...")

slam.stop()
cam.stop()
print("Done.")
