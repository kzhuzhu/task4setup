import numpy as np
from fetch_model import SetupTablePolicy
from safety import SafetyFilter


class Model:
    def __init__(self):
        self.policy = SetupTablePolicy()
        self.safety = SafetyFilter()

    def reset(self):
        self.policy.reset()
        self.safety.reset()

    def act(self, observation):
        """
        observation: np.ndarray (flattened) OR dict
        return: np.ndarray shape (13,)
        """

        # ---- normalize observation ----
        if isinstance(observation, dict):
            obs = np.concatenate([
                observation.get("eef_pos", np.zeros(3)),
                observation.get("object_pos", np.zeros(3)),
                observation.get("goal_pos", np.zeros(3)),
            ])
        else:
            obs = np.asarray(observation, dtype=np.float32)

        # ---- policy ----
        action = self.policy.act(obs)

        # ---- safety + smoothing ----
        action = self.safety.filter(action)

        return action
