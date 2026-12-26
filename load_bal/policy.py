"""Runs the trained agent with NumPy alone, so the web app doesn't need PyTorch."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from load_bal.load_env import apply_action, observe

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "ppo_policy.npz"


@lru_cache(maxsize=1)
def _weights():
    return dict(np.load(WEIGHTS))


def agent(observation, backlog):
    w = _weights()
    hidden = np.tanh(w["w1"] @ observation + w["b1"])
    hidden = np.tanh(w["w2"] @ hidden + w["b2"])
    return float(np.clip(w["w3"] @ hidden + w["b3"], -1, 1)[0])


def simple_rule(observation, backlog):
    """Delay above 90% of capacity, release below 70%.

    These limits did best of the ten pairs tried, so the agent gets a fair rival.
    """
    metered = observation[0]
    if metered > 0.90:
        return 1.0
    return -1.0 if metered < 0.70 and backlog > 0 else 0.0


def no_control(observation, backlog):
    return 0.0


def simulate(rows, controller):
    """Run a controller over consecutive hours. Returns loads, delayed energy and actions."""
    backlog, loads, backlogs, actions = 0.0, [], [], []
    for step, row in enumerate(rows):
        action = controller(observe(rows, step, backlog), backlog)
        load, backlog = apply_action(row["actual_load"], backlog, action)
        loads.append(load)
        backlogs.append(backlog)
        actions.append(action)
    return {"load": np.array(loads), "backlog": np.array(backlogs), "action": np.array(actions)}


def summarise(result):
    load = result["load"]
    return {
        "overload_hours": int((load > 1.0).sum()),
        "overload_energy": float(np.maximum(load - 1.0, 0).sum()),
        "peak": float(load.max()),
    }
