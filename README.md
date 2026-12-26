# Self-Optimizing Power Grid

A simulated Mumbai grid where machine learning finds electricity theft, and a
reinforcement-learning agent moves demand away from overloaded hours.

**Built with:** Python, scikit-learn, Stable-Baselines3 (PPO), Gymnasium, PyTorch, Flask, SQLite, Chart.js

![Load on one transformer over three days. Without control it passes 100% each evening; with the agent it stays near or below it](docs/screenshot.png)

- **Theft detection:** a random forest that flags suspicious meters and says why.
- **Load balancing:** a PPO agent, trained in a custom Gymnasium environment, that delays
  flexible demand such as cooling and water heating, then supplies it later.
- **Forecasting:** next-day load for each zone.
- **Web app:** bill comparison, the best time to run an appliance, a zone map, and tools
  for utility staff.

Everything is simulated. Nothing here uses or controls a real electricity network.

## Results

You can reproduce all of these with the commands below. Everything is measured on homes
and days that the models never saw.

**Load balancing**, over 4,608 test hours:

| Controller | Overloaded hours | Average peak |
| --- | ---: | ---: |
| No control | 118 | 98.8% |
| Best of ten hand-set rules | 32 | 95.8% |
| PPO agent | **14** | **91.0%** |
| PPO agent, theft estimate hidden | 13 | 91.2% |

The last row matters. Telling the agent how much theft to expect did **not** help in this
simulation, because it can see trouble coming from the load itself.

**Theft detection**, with 12% of homes stealing: ROC-AUC 0.95, PR-AUC 0.84, precision 80%,
recall 71%.

**Forecasting:** 2.6 percentage points of average error, against 5.0 for assuming each day
repeats the one before.

## Run it

```bash
git clone https://github.com/thehaniyaakhtar/Self-Optimizing-Power-Grid-AI-for-Real-Time-Energy-Fraud-Detection-and-Load-Balancing.git power-grid
cd power-grid
python -m venv venv
venv\Scripts\activate          # Windows; on Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. The data and trained agent are included. The theft and forecast
models train themselves in a few seconds the first time they are used.

To rebuild everything:

```bash
pip install -r requirements-training.txt
python generate_data.py
python -m fraud_balance.Fraud_Detection
python -m load_bal.train_agent      # a few minutes, no GPU needed
```

## How it works

```text
generate_data.py ─┬─> households.csv ──> theft model ──────────┐
                  └─> zone_loads.csv ─┬─> forecaster ──────────┼─> Flask app
                                      └─> Gymnasium ─> PPO agent ┘
```

**Synthetic homes.** A Gaussian copula links household size, appliance use, consumption and
power factor. Some homes then bypass part of their meter. That lowers the metered energy,
but not the current in the line. The model has to find that mismatch, because no rule in
the readings gives the label away.

**The agent.** Each step is one hour. It sees the metered load, time, temperature,
renewables, estimated theft and how much energy is already delayed. It can hold back up to
15% of the load, or release what it delayed. The reward penalises overloads strongly,
near-capacity running mildly, and long delays slightly.

**Serving it.** The trained network is saved as plain arrays and run with NumPy, so the web
app doesn't need PyTorch.

| Path | What it is |
| --- | --- |
| `generate_data.py` | Both synthetic datasets |
| `fraud_balance/` | Theft model, and the original exploration notebook |
| `load_bal/` | Environment, agent and training |
| `forecasting.py` | Load forecasts |
| `app.py`, `templates/`, `static/` | Web app |

## Research background

This began as a final-year B.Tech project. Its manuscript used an earlier dataset and
simulation that are not in this repository, so its figures can't be reproduced here and
aren't comparable with the results above. It reported 79.9% theft-detection accuracy, a
35-45% reduction in transformer overloads, and this comparison of synthetic data methods:

| Evaluation Metric | Gaussian Copula | CopulaGAN |
|---|---:|---:|
| Column Shape Score | 95.43% | 84.60% |
| Column Pair Trends Score | 93.89% | 78.70% |
| Overall Quality Score | 94.66% | 81.65% |

## Deploy

Use `gunicorn app:app` as the start command, and set `SECRET_KEY` to a long random value.
Accounts are stored in SQLite unless `DATABASE_URL` points to another database. Many hosts
delete local files on each deploy, which would delete accounts too.

## Test

```bash
python -m unittest discover -s tests -t .
```

## Limits

- Simulated theft follows patterns chosen for this project. Real theft is messier.
- The agent assumes that 15% of demand can be delayed and that people agree to it.
- Each zone is one transformer, with no network between them.
- A flagged meter is a reason to inspect, never proof of theft.
