import zmq
import numpy as np
import json
import time

PC_IP = "192.168.1.35"
PORT = 5555

ctx = zmq.Context.instance()
sock = ctx.socket(zmq.PUSH)
sock.setsockopt(zmq.SNDHWM, 2)
sock.setsockopt(zmq.LINGER, 0)
sock.connect(f"tcp://{PC_IP}:{PORT}")

print("Connected to:", f"tcp://{PC_IP}:{PORT}")

i = 0
while True:
    arr = np.random.rand(480, 640, 3).astype(np.float32)
    meta = {"shape": arr.shape, "dtype": str(arr.dtype), "i": i}

    sock.send_multipart([json.dumps(meta).encode(), arr.tobytes()], copy=False)
    print("Queued frame", i)
    i += 1
    time.sleep(0.01)
