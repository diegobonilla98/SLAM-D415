import numpy as np

from so3_utils import skew, so3_exp, so3_log, make_T


GRAVITY_NOMINAL = 9.80665


class StateEstimator:
    def __init__(
        self,
        T_IC=None,
        gravity=None,
        sigma_gyro=1e-3,
        sigma_accel=1e-2,
        sigma_bg=1e-5,
        sigma_ba=1e-4,
        init_window_s=1.0,
        init_max_gyro_std=0.05,
    ):
        if T_IC is None:
            T_IC = np.eye(4, dtype=np.float64)
        self.T_IC = T_IC.astype(np.float64)
        self.T_CI = np.eye(4, dtype=np.float64)
        self.T_CI[:3, :3] = T_IC[:3, :3].T
        self.T_CI[:3, 3] = -(T_IC[:3, :3].T @ T_IC[:3, 3])

        if gravity is None:
            gravity = np.array([0.0, 0.0, -GRAVITY_NOMINAL], dtype=np.float64)
        self.g = gravity.astype(np.float64)

        self.sigma_gyro = float(sigma_gyro)
        self.sigma_accel = float(sigma_accel)
        self.sigma_bg = float(sigma_bg)
        self.sigma_ba = float(sigma_ba)
        self.init_window_s = float(init_window_s)
        self.init_max_gyro_std = float(init_max_gyro_std)

        self.R_WI = np.eye(3, dtype=np.float64)
        self.v_W = np.zeros(3, dtype=np.float64)
        self.p_W = np.zeros(3, dtype=np.float64)
        self.b_g = np.zeros(3, dtype=np.float64)
        self.b_a = np.zeros(3, dtype=np.float64)

        self.P = np.eye(15, dtype=np.float64) * 1e-2

        self._initialized = False
        self._last_imu_t_us = None
        self._last_visual_update_frame = 0
        self._visual_update_count = 0

    def is_initialized(self):
        return self._initialized

    def initialize_from_imu_window(self, imu_samples):
        accels = []
        gyros = []
        for s in imu_samples:
            if s.kind == "accel":
                accels.append(s.xyz)
            elif s.kind == "gyro":
                gyros.append(s.xyz)

        if len(accels) < 10 or len(gyros) < 10:
            return False

        gyros_arr = np.array(gyros, dtype=np.float64)
        accels_arr = np.array(accels, dtype=np.float64)

        gyro_std = np.std(gyros_arr, axis=0)
        if np.max(gyro_std) > self.init_max_gyro_std:
            return False

        self.b_g = np.mean(gyros_arr, axis=0)
        mean_accel = np.mean(accels_arr, axis=0)

        g_body = mean_accel - self.b_a
        g_norm = np.linalg.norm(g_body)
        if g_norm < 1.0:
            return False

        g_body_unit = g_body / g_norm
        g_world_unit = -self.g / np.linalg.norm(self.g)

        v = np.cross(g_body_unit, g_world_unit)
        s = np.linalg.norm(v)
        c = np.dot(g_body_unit, g_world_unit)

        if s < 1e-8:
            if c > 0:
                self.R_WI = np.eye(3, dtype=np.float64)
            else:
                self.R_WI = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
        else:
            vx = skew(v)
            self.R_WI = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))

        self.v_W = np.zeros(3, dtype=np.float64)
        self.p_W = np.zeros(3, dtype=np.float64)

        self.P = np.eye(15, dtype=np.float64)
        self.P[0:3, 0:3] *= 0.01
        self.P[3:6, 3:6] *= 0.01
        self.P[6:9, 6:9] *= 0.001
        self.P[9:12, 9:12] *= self.sigma_bg ** 2
        self.P[12:15, 12:15] *= self.sigma_ba ** 2

        if len(imu_samples) > 0:
            self._last_imu_t_us = imu_samples[-1].t_us

        self._initialized = True
        return True

    def propagate(self, imu_samples):
        if not self._initialized:
            return

        accels = []
        gyros = []
        for s in imu_samples:
            if s.kind == "accel":
                accels.append((s.t_us, s.xyz))
            elif s.kind == "gyro":
                gyros.append((s.t_us, s.xyz))

        if len(accels) == 0 or len(gyros) == 0:
            return

        merged = []
        ai = 0
        gi = 0
        last_a = accels[0][1]
        last_g = gyros[0][1]
        all_ts = sorted(set([a[0] for a in accels] + [g[0] for g in gyros]))

        for t_us in all_ts:
            while ai < len(accels) and accels[ai][0] <= t_us:
                last_a = accels[ai][1]
                ai += 1
            while gi < len(gyros) and gyros[gi][0] <= t_us:
                last_g = gyros[gi][1]
                gi += 1
            merged.append((t_us, last_g, last_a))

        for i in range(1, len(merged)):
            t_prev_us = merged[i - 1][0]
            t_curr_us = merged[i][0]
            if self._last_imu_t_us is not None and t_curr_us <= self._last_imu_t_us:
                continue

            dt = (t_curr_us - t_prev_us) * 1e-6
            if dt <= 0 or dt > 0.5:
                continue

            omega_m = merged[i][1]
            a_m = merged[i][2]

            omega = omega_m - self.b_g
            a = a_m - self.b_a

            phi = omega * dt
            dR = so3_exp(phi)

            Ra = self.R_WI @ a
            self.p_W = self.p_W + self.v_W * dt + 0.5 * (Ra + self.g) * dt * dt
            self.v_W = self.v_W + (Ra + self.g) * dt
            self.R_WI = self.R_WI @ dR

            F = np.eye(15, dtype=np.float64)
            F[0:3, 0:3] = dR.T
            F[0:3, 9:12] = -np.eye(3) * dt
            F[3:6, 0:3] = -self.R_WI @ skew(a) * dt
            F[3:6, 12:15] = -self.R_WI * dt
            F[6:9, 3:6] = np.eye(3) * dt

            G = np.zeros((15, 12), dtype=np.float64)
            G[0:3, 0:3] = -np.eye(3) * dt
            G[3:6, 3:6] = -self.R_WI * dt
            G[9:12, 6:9] = np.eye(3) * dt
            G[12:15, 9:12] = np.eye(3) * dt

            Q = np.diag([
                self.sigma_gyro ** 2, self.sigma_gyro ** 2, self.sigma_gyro ** 2,
                self.sigma_accel ** 2, self.sigma_accel ** 2, self.sigma_accel ** 2,
                self.sigma_bg ** 2, self.sigma_bg ** 2, self.sigma_bg ** 2,
                self.sigma_ba ** 2, self.sigma_ba ** 2, self.sigma_ba ** 2,
            ]) / dt

            self.P = F @ self.P @ F.T + G @ Q @ G.T
            self.P = 0.5 * (self.P + self.P.T)

            self._last_imu_t_us = t_curr_us

    def update_visual(self, vo_result):
        if not self._initialized or not vo_result.success:
            return

        T_WI_pred = make_T(self.R_WI, self.p_W)
        T_WC_pred = T_WI_pred @ self.T_IC
        R_WC_pred = T_WC_pred[:3, :3]
        p_WC_pred = T_WC_pred[:3, 3]

        T_WC_vo = vo_result.T_WC
        R_WC_vo = T_WC_vo[:3, :3]
        p_WC_vo = T_WC_vo[:3, 3]

        r_R = so3_log(R_WC_pred.T @ R_WC_vo)
        r_p = p_WC_vo - p_WC_pred
        r = np.concatenate([r_R, r_p])

        R_IC = self.T_IC[:3, :3]
        p_IC = self.T_IC[:3, 3]

        H = np.zeros((6, 15), dtype=np.float64)
        H[0:3, 0:3] = R_IC.T
        H[3:6, 0:3] = -self.R_WI @ skew(R_IC @ np.zeros(3) + p_IC)
        H[3:6, 6:9] = np.eye(3)

        R_meas = np.diag(vo_result.R_meas)

        S = H @ self.P @ H.T + R_meas
        S = 0.5 * (S + S.T)

        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ r

        self.R_WI = self.R_WI @ so3_exp(dx[0:3])
        self.v_W = self.v_W + dx[3:6]
        self.p_W = self.p_W + dx[6:9]
        self.b_g = self.b_g + dx[9:12]
        self.b_a = self.b_a + dx[12:15]

        I_KH = np.eye(15, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        self._visual_update_count += 1

    def get_camera_pose(self):
        T_WI = make_T(self.R_WI, self.p_W)
        return T_WI @ self.T_IC

    def get_pose_covariance(self):
        return np.array([
            self.P[0, 0], self.P[1, 1], self.P[2, 2],
            self.P[6, 6], self.P[7, 7], self.P[8, 8],
        ], dtype=np.float64)

    def get_biases(self):
        return self.b_g.copy(), self.b_a.copy()

    def get_velocity(self):
        return self.v_W.copy()

    def get_visual_update_count(self):
        return self._visual_update_count
