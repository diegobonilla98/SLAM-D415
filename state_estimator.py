import numpy as np


class StateEstimator:
    def __init__(self):
        self.T_WC = np.eye(4)

    def update(self, T_WC):
        self.T_WC = T_WC

    def get_pose(self):
        return self.T_WC.copy()
