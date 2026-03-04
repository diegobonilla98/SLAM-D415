import time

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camera_thread import RealSenseThread

print("Initializing RealSense...")
cam = RealSenseThread()

print("Starting all threads...")
cam.start()

time.sleep(1.0)

print("\nPolling sensor data (Ctrl+C to stop)\n")

while True:
    cam_sample = cam.get_latest()

    now = time.monotonic()
    data = {"query_time": now}

    if cam_sample:
        t, color, depth = cam_sample
        valid_depth_frac = float((depth > 0).mean())
        center_depth_m = float(depth[depth.shape[0] // 2, depth.shape[1] // 2]) * cam.depth_scale
        data["camera"] = {
            "timestamp": t,
            "age_ms": round((now - t) * 1000, 2),
            "color_shape": list(color.shape),
            "depth_shape": list(depth.shape),
            "depth_scale": round(cam.depth_scale, 6),
            "valid_depth_frac": round(valid_depth_frac, 3),
            "center_depth_m": round(center_depth_m, 4),
        }
    else:
        data["camera"] = None

    all_ages = []
    for key in ("camera",):
        if data[key] and "age_ms" in data[key]:
            all_ages.append((key, data[key]["age_ms"]))
    if all_ages:
        data["max_staleness_ms"] = round(max(a for _, a in all_ages), 2)
        data["sync_spread_ms"] = round(max(a for _, a in all_ages) - min(a for _, a in all_ages), 2)

    print("-" * 72)
    for key, val in data.items():
        if isinstance(val, dict):
            print(f"  {key}:")
            for k, v in val.items():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {val}")

    time.sleep(0.5)
