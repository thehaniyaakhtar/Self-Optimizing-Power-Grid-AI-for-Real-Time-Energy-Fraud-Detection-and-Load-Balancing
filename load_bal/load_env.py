"""A Gymnasium environment for shifting flexible demand on one transformer.

Each step is an hour. The agent can delay some flexible use (cooling, water
heating, EV charging) or let delayed use run. Nothing disappears: energy that is
delayed has to be supplied later.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

FLEXIBLE_SHARE = 0.15     # of the load can be delayed in any hour
MAX_BACKLOG = 0.6         # delayed energy, in hours of full capacity
MAX_RELEASE = 0.2         # of capacity
EPISODE_HOURS = 72
OBSERVATION_NAMES = [
    "metered load", "change since last hour", "hour (sin)", "hour (cos)", "temperature",
    "renewables", "suspected theft", "delayed energy",
]


def observe(rows, step, backlog):
    """What the agent sees. The true load isn't included, because meters miss
    stolen power. The suspected theft share is, so it can allow for that."""
    row, previous = rows[step], rows[max(step - 1, 0)]
    angle = 2 * np.pi * row["hour_of_day"] / 24
    return np.array([
        row["metered_load"], (row["metered_load"] - previous["metered_load"]) * 5,
        np.sin(angle), np.cos(angle), (row["temperature_c"] - 28) / 8,
        row["renewable_contribution_percent"] / 40, row["fraud_share"] * 5, backlog / MAX_BACKLOG,
    ], dtype=np.float32)


def apply_action(load, backlog, action):
    """Positive delays demand, negative releases it. Returns (new load, new backlog)."""
    action = float(np.clip(action, -1, 1))
    if action >= 0:
        moved = min(action * FLEXIBLE_SHARE * load, MAX_BACKLOG - backlog)
    else:
        moved = -min(-action * MAX_RELEASE, backlog)
    return load - moved, backlog + moved


class LoadBalancingEnv(gym.Env):
    """rows is a list of dictionaries, one per hour, for a single zone."""

    metadata = {"render_modes": []}

    def __init__(self, series, episode_hours=EPISODE_HOURS):
        self.series = series
        self.episode_hours = episode_hours
        self.observation_space = spaces.Box(-5, 5, (len(OBSERVATION_NAMES),), np.float32)
        self.action_space = spaces.Box(-1, 1, (1,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rows = self.series[self.np_random.integers(len(self.series))]
        # Always starts at midnight.
        start = 24 * int(self.np_random.integers((len(rows) - self.episode_hours - 1) // 24 + 1))
        self.rows = rows[start:start + self.episode_hours + 1]
        self.step_number, self.backlog = 0, 0.0
        return observe(self.rows, 0, 0.0), {}

    def step(self, action):
        row = self.rows[self.step_number]
        load, self.backlog = apply_action(row["actual_load"], self.backlog, action[0])

        reward = -20.0 * max(load - 1.0, 0)           # overload: strong penalty
        reward -= 3.0 * max(load - 0.9, 0)            # close to the limit: mild penalty
        reward -= 0.05 * self.backlog                 # people are waiting
        reward -= 0.02 * abs(float(action[0]))        # don't interfere without reason
        if action[0] < 0:                             # run delayed use on clean power
            reward += 0.05 * row["renewable_contribution_percent"] / 40 * min(1, self.backlog * 5)

        self.step_number += 1
        done = self.step_number >= self.episode_hours
        if done:
            reward -= 2.0 * self.backlog              # delayed use has to be supplied
        info = {"load": load, "overload": load > 1.0}
        return observe(self.rows, self.step_number, self.backlog), float(reward), done, False, info
