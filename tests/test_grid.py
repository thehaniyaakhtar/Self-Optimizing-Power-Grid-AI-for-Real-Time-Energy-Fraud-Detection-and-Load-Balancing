import os
import tempfile
import unittest

os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"

import numpy as np

import app as web
from fraud_balance.Fraud_Detection import get_model
from forecasting import get_forecaster
from load_bal.load_env import FLEXIBLE_SHARE, LoadBalancingEnv, apply_action
from load_bal.policy import agent, no_control, simulate, summarise


class ModelTests(unittest.TestCase):
    def test_theft_model_beats_guessing_and_explains_itself(self):
        model = get_model()
        self.assertGreater(model.metrics["roc_auc"], 0.9)
        bypassed = model.check({**web.EXAMPLES["Bypassed meter"], "zero_consumption_flag": 0})
        ordinary = model.check({**web.EXAMPLES["Ordinary home"], "zero_consumption_flag": 0})
        self.assertTrue(bypassed["flagged"] and bypassed["reasons"])
        self.assertFalse(ordinary["flagged"])

    def test_forecast_beats_repeating_yesterday(self):
        metrics = get_forecaster().metrics
        self.assertLess(metrics["error"], metrics["same_as_yesterday_error"])

    def test_delayed_energy_is_never_lost(self):
        rng = np.random.default_rng(0)
        backlog = 0.0
        for load, action in zip(rng.uniform(0.4, 1.2, 500), rng.uniform(-1.5, 1.5, 500)):
            new_load, new_backlog = apply_action(load, backlog, action)
            self.assertAlmostEqual(new_load + new_backlog, load + backlog)
            self.assertGreaterEqual(new_load, load * (1 - FLEXIBLE_SHARE) - 1e-9)
            self.assertGreaterEqual(new_backlog, -1e-9)
            backlog = new_backlog

    def test_agent_reduces_overloads(self):
        for period in web.stressful_periods():
            before, after = (summarise(simulate(period["rows"], c)) for c in (no_control, agent))
            self.assertLess(after["overload_energy"], before["overload_energy"])

    def test_environment_follows_the_gymnasium_rules(self):
        from gymnasium.utils.env_checker import check_env
        rows = web.stressful_periods()[0]["rows"]
        check_env(LoadBalancingEnv([rows + [rows[-1]]]), skip_render_check=True)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()

    def test_every_page_opens(self):
        for rule in web.app.url_map.iter_rules():
            if "GET" in rule.methods and not rule.arguments:
                self.assertEqual(self.client.get(rule.rule, follow_redirects=True).status_code, 200, rule.rule)

    def test_accounts_need_the_right_password(self):
        account = {"username": "asha", "password": "correct horse"}
        self.assertEqual(self.client.post("/signup", data=account).status_code, 302)
        self.client.post("/logout")
        wrong = self.client.post("/login", data={**account, "password": "anything"})
        self.assertIn(b"match", wrong.data)
        self.assertEqual(self.client.post("/login", data=account).status_code, 302)
        self.assertIn(b"taken", self.client.post("/signup", data=account).data)
        bill = {"units": 260, "people": 4, "home": "Apartment", "appliances": "Medium"}
        self.assertIn(b"Your earlier checks", self.client.post("/fraud-detection", data=bill).data)
        with web.app.app_context():
            self.assertNotIn("horse", web.User.query.first().password)

    def test_tools_answer_and_reject_bad_input(self):
        self.assertIn(b"Start at", self.client.post("/load-balancing", data={"zone": "Tata South", "hours": 2, "usual": 20}).data)
        self.assertIn(b"must be a number", self.client.post("/fraud-detection", data={"units": "x", "people": 2}).data)
        bad = self.client.post("/fraud-detection-pro", json={"voltage_v": 9999})
        self.assertEqual(bad.status_code, 400)
        good = self.client.post("/fraud-detection-pro", json=web.EXAMPLES["Bypassed meter"])
        self.assertTrue(good.get_json()["flagged"])


if __name__ == "__main__":
    unittest.main()
