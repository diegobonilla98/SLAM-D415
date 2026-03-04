from smbus2 import SMBus, i2c_msg
import pynmea2
import time

bus_id = 1
addr = 0x42

def i2c_read(addr, reg, n, bus):
    w = i2c_msg.write(addr, [reg])
    r = i2c_msg.read(addr, n)
    bus.i2c_rdwr(w, r)
    return bytes(r)

def available_bytes(bus):
    b = i2c_read(addr, 0xFD, 2, bus)
    a1 = (b[0] << 8) | b[1]
    a2 = (b[1] << 8) | b[0]
    a = a1 if 0 <= a1 <= 8192 else a2
    return a

def read_stream(bus, n):
    out = bytearray()
    while n > 0:
        chunk = min(n, 256)
        out.extend(i2c_read(addr, 0xFF, chunk, bus))
        n -= chunk
    return bytes(out)

with SMBus(bus_id) as bus:
    buf = bytearray()
    last = None

    while True:
        n = available_bytes(bus)
        if n > 0:
            buf.extend(read_stream(bus, n))

            while b"\n" in buf:
                line, _, rest = buf.partition(b"\n")
                buf = bytearray(rest)

                s = line.decode("ascii", errors="ignore").strip()
                if not s.startswith("$"):
                    continue

                try:
                    msg = pynmea2.parse(s)
                except Exception:
                    continue

                if msg.sentence_type in ("GGA", "RMC"):
                    lat = getattr(msg, "latitude", None)
                    lon = getattr(msg, "longitude", None)
                    if lat is not None and lon is not None and (lat != 0.0 or lon != 0.0):
                        fix = (lat, lon)
                        if fix != last:
                            print(f"{lat:.7f}, {lon:.7f}  ({msg.sentence_type})")
                            last = fix

        time.sleep(0.05)
