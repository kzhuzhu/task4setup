# Fetch Setup Table Policy (Logic-only)

This repository implements a logic-only Fetch setup-table policy
compatible with the Konnex Fetch Interface.

- No simulator
- Action space: 13D (ee delta + quaternion + gripper)
- Observation: flattened numpy array or dict

Entry point: `robot.py`
