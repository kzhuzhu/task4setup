import numpy as np
from robot import Model

model = Model()
model.reset()

obs = np.array([
    0.0, 0.0, 0.3,   # eef
    0.1, 0.0, 0.2,   # object
    0.3, 0.2, 0.2    # goal
], dtype=np.float32)

for step in range(10):
    action = model.act(obs)
    print(f"step {step} | action shape {action.shape} | {action}")
    assert action.shape == (13,)
