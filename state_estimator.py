import numpy as np


def _rigid_inv(T):
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.empty((4, 4), dtype=T.dtype)
    out[:3, :3] = R.T
    out[:3, 3] = -(R.T @ t)
    out[3, :] = (0, 0, 0, 1)
    return out


class StateEstimator:
    def __init__(self):
        self.T_WC = np.eye(4)
        self.T_WC_prev = np.eye(4)
        self._prev_Rt = np.eye(4)
        self._vo_fail_count = 0

    def update_visual(self, T_vo, confidence):
        self.T_WC = self.T_WC_prev @ _rigid_inv(T_vo)
        self._prev_Rt = T_vo
        self.T_WC_prev = self.T_WC.copy()
        self._vo_fail_count = 0

    def notify_vo_failure(self):
        self._vo_fail_count += 1

    def get_pose(self):
        return self.T_WC.copy()

    def get_motion_prior(self):
        return self._prev_Rt.copy()
