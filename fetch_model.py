import numpy as np


class SetupTablePolicy:
    def __init__(self):
        self.phase = "reach"

    def reset(self):
        self.phase = "reach"

    def act(self, obs: np.ndarray) -> np.ndarray:
        """
        obs: [eef_x, eef_y, eef_z, obj_x, obj_y, obj_z, goal_x, goal_y, goal_z]
        """

        eef = obs[0:3]
        obj = obs[3:6]
        goal = obs[6:9]

        action = np.zeros(13, dtype=np.float32)

        if self.phase == "reach":
            delta = obj - eef
            if np.linalg.norm(delta) < 0.02:
                self.phase = "grasp"
            action[0:3] = delta * 2.0
            action[7] = -1.0  # open gripper

        elif self.phase == "grasp":
            action[7] = 1.0  # close gripper
            self.phase = "lift"

        elif self.phase == "lift":
            action[2] = 0.5
            self.phase = "move"

        elif self.phase == "move":
            delta = goal - obj
            action[0:3] = delta * 2.0
            if np.linalg.norm(delta) < 0.02:
                self.phase = "release"

        elif self.phase == "release":
            action[7] = -1.0

        # quaternion fixed (identity)
        action[3:7] = np.array([0, 0, 0, 1], dtype=np.float32)

        # clamp [-1, 1]
        action = np.clip(action, -1.0, 1.0)
        return action
