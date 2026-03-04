import pyrealsense2 as rs
import numpy as np

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()
print("depth_scale:", depth_scale)

for i in range(120):
    frames = pipeline.wait_for_frames()
    depth = frames.get_depth_frame()
    color = frames.get_color_frame()
    if not depth or not color:
        print("missing frame", i)
        continue
    d = np.asanyarray(depth.get_data())
    c = np.asanyarray(color.get_data())
    print(i, d.shape, c.shape, "depth_valid_frac", float((d > 0).mean()))

pipeline.stop()
