"""Forecasts the next day's load in each zone, hour by hour."""
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DATA = Path(__file__).resolve().parent / "data" / "zone_loads.csv"
FEATURES = ["zone_code", "hour_of_day", "weekday", "temperature_c", "humidity_percent", "yesterday", "last_week"]
TEST_DAYS = 14


def add_features(loads):
    df = loads.sort_values(["zone", "timestamp"]).copy()
    df["zone_code"] = df["zone"].astype("category").cat.codes
    df["weekday"] = df["timestamp"].dt.day_of_week
    by_zone = df.groupby("zone")["actual_load"]
    df["yesterday"], df["last_week"] = by_zone.shift(24), by_zone.shift(24 * 7)
    return df.dropna()


class Forecaster:
    """The last two weeks are never trained on. The app shows the final day, so
    each forecast can be compared with what the simulation really did."""

    def __init__(self, loads):
        data = add_features(loads)
        cutoff = data["timestamp"].max() - pd.Timedelta(days=TEST_DAYS)
        train, test = data[data["timestamp"] <= cutoff], data[data["timestamp"] > cutoff].copy()
        model = HistGradientBoostingRegressor(random_state=0).fit(train[FEATURES], train["actual_load"])
        test["forecast"] = model.predict(test[FEATURES])
        self.metrics = {
            "error": float((test["forecast"] - test["actual_load"]).abs().mean()),
            "same_as_yesterday_error": float((test["yesterday"] - test["actual_load"]).abs().mean()),
        }
        self.today = test["timestamp"].max().normalize()
        self.day = test[test["timestamp"] >= self.today]

    def zone(self, name):
        return self.day[self.day["zone"] == name].sort_values("hour_of_day")


@lru_cache(maxsize=1)
def get_loads():
    return pd.read_csv(DATA, parse_dates=["timestamp"])


@lru_cache(maxsize=1)
def get_forecaster():
    return Forecaster(get_loads())
