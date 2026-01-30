import numpy as np


class SafetyFilter:
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        self.prev_action = np.zeros(13, dtype=np.float32)

    def reset(self):
        self.prev_action[:] = 0.0

    def filter(self, action: np.ndarray) -> np.ndarray:
        # smoothing (EMA)
        smoothed = self.alpha * action + (1 - self.alpha) * self.prev_action

        # hard clamp
        smoothed = np.clip(smoothed, -1.0, 1.0)

        self.prev_action = smoothed.copy()
        return smoothed
