"""Trains the PPO agent and compares it with simpler choices on unseen days.

    pip install -r requirements-training.txt
    python -m load_bal.train_agent
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from load_bal.load_env import OBSERVATION_NAMES, LoadBalancingEnv
from load_bal.policy import WEIGHTS, _weights, agent, no_control, simple_rule, simulate, summarise

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "models" / "load_balancing_results.json"


def split_days(loads):
    """Every fifth block of three days is held back for testing, so both parts
    include every season."""
    day = (loads["timestamp"] - loads["timestamp"].min()).dt.days
    return loads[day // 3 % 5 != 4], loads[day // 3 % 5 == 4]


def blocks(loads, days=3):
    """Unbroken runs of three days, one list of hourly rows each."""
    out = []
    for _, zone in loads.groupby("zone"):
        zone = zone.sort_values("timestamp")
        block = (zone["timestamp"] - pd.Timestamp("2026-01-01")).dt.days // days
        out += [group.to_dict("records") for _, group in zone.groupby(block) if len(group) == days * 24]
    return out


def export(model):
    state = model.policy.state_dict()
    names = {"1": "mlp_extractor.policy_net.0", "2": "mlp_extractor.policy_net.2", "3": "action_net"}
    WEIGHTS.parent.mkdir(exist_ok=True)
    np.savez(WEIGHTS, **{f"{kind}{n}": state[f"{layer}.{full}"].cpu().numpy()
                         for n, layer in names.items() for kind, full in (("w", "weight"), ("b", "bias"))})
    _weights.cache_clear()


def agent_without_theft_signal(observation, backlog):
    """The same agent, told every zone has the average amount of theft."""
    observation = observation.copy()
    observation[OBSERVATION_NAMES.index("suspected theft")] = 0.075 * 5
    return agent(observation, backlog)


def evaluate(test):
    results = {}
    for name, controller in (
        ("No control", no_control), ("Tuned rule", simple_rule),
        ("PPO agent, theft signal hidden", agent_without_theft_signal), ("PPO agent", agent),
    ):
        runs = [simulate(rows, controller) for rows in test]
        parts = pd.DataFrame([summarise(run) for run in runs])
        results[name] = {
            "overload_hours": int(parts["overload_hours"].sum()),
            "overload_energy": round(float(parts["overload_energy"].sum()), 3),
            "average_peak": round(float(parts["peak"].mean()), 3),
            "left_delayed": round(float(np.mean([run["backlog"][-1] for run in runs])), 3),
        }
    results["test_hours"] = sum(len(rows) for rows in test)
    return results


def train_agent(train, steps):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    # Mild days teach nothing, because doing nothing is already right. Repeating the
    # stressful ones keeps them from being drowned out. Test days are left as they are.
    stressed = [rows for rows in train if max(row["actual_load"] for row in rows) > 0.95]
    train = train + stressed * 3
    # The extra row lets the last step of an episode look one hour ahead.
    train = [rows + [rows[-1]] for rows in train]

    environment = make_vec_env(lambda: LoadBalancingEnv(train), n_envs=8, seed=0)
    model = PPO("MlpPolicy", environment, seed=0, device="cpu", n_steps=576, batch_size=256,
                gamma=0.97, ent_coef=0.0, learning_rate=lambda left: 1e-3 * left,
                policy_kwargs={"log_std_init": -0.7})
    model.learn(steps)
    export(model)

    # The exported copy must behave exactly like the original.
    sample = environment.observation_space.sample()
    assert abs(model.predict(sample, deterministic=True)[0][0] - agent(sample, 0)) < 1e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--steps", type=int, default=1_000_000)
    args = parser.parse_args()

    loads = pd.read_csv(ROOT / "data" / "zone_loads.csv", parse_dates=["timestamp"])
    train, test = (blocks(part) for part in split_days(loads))
    if not args.evaluate_only:
        train_agent(train, args.steps)

    results = evaluate(test)
    RESULTS.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
