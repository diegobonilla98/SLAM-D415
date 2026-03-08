import numpy as np


_EYE3 = np.eye(3, dtype=np.float64)
_EYE4 = np.eye(4, dtype=np.float64)


def skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def so3_exp(phi):
    theta = np.linalg.norm(phi)
    if theta < 1e-10:
        return _EYE3 + skew(phi)
    K = skew(phi / theta)
    return _EYE3 + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def so3_log(R):
    cos_a = np.clip((R[0, 0] + R[1, 1] + R[2, 2] - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_a)
    if theta < 1e-10:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    factor = theta / (2.0 * np.sin(theta))
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * factor


def rigid_inv(T):
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.empty((4, 4), dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -(R.T @ t)
    out[3, :] = (0.0, 0.0, 0.0, 1.0)
    return out


def make_T(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t.ravel()
    return T


def so3_left_jacobian(phi):
    theta = np.linalg.norm(phi)
    if theta < 1e-10:
        return _EYE3 + 0.5 * skew(phi)
    K = skew(phi / theta)
    return _EYE3 + ((1.0 - np.cos(theta)) / theta) * K + ((theta - np.sin(theta)) / theta) * (K @ K)
